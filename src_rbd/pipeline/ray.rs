use super::RbdState;
use crate::math::Vec3;
use khal::{
    backend::{GpuBuffer, WebGpu},
    re_exports::wgpu,
};

// Keep storage layouts in sync with ray.wgsl. The shape tags are part of
// the shader ABI, not a second application-level shape registry.
const _: () = {
    use crate::shaders::shapes::*;
    assert!(SHAPE_TYPE_BALL == 0 && SHAPE_TYPE_CUBOID == 1 && SHAPE_TYPE_CAPSULE == 2);
    assert!(SHAPE_TYPE_CONVEX_POLY == 7);
    assert!(size_of::<ImpulseQuery>() == 48 && size_of::<RayHitData>() == 32);
    assert!(size_of::<Shape>() == 48);
    assert!(size_of::<crate::LocalMassProperties>() == 64);
    assert!(size_of::<crate::Velocity>() == 32);
    assert!(size_of::<crate::math::Pose>() == 32);
    assert!(size_of::<crate::rapier::geometry::InteractionGroups>() == 12);
};

/// One 48-byte GPU command. A ray uses a normalized direction and a maximum
/// distance. A direct impulse uses a global body slot and an optional point.
/// A zero-filled record is inactive, suitable for GPU-generated sparse volleys.
/// WGSL layout: origin (vec3f), kind (u32), direction (vec3f), limit (f32),
/// impulse (vec3f), index (u32). Kind 1 selects an environment by index.
/// Kinds 2 (point) and 3 (center) select a global body by index.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpulseQuery {
    origin: [f32; 3],
    kind: u32,
    direction: [f32; 3],
    limit: f32,
    impulse: [f32; 3],
    index: u32,
}
impl ImpulseQuery {
    /// Cast a solid ray in one environment. Zero impulse gives a pure query.
    pub fn ray(batch: u32, origin: Vec3, direction: Vec3, limit: f32, impulse: Vec3) -> Self {
        assert!(origin.is_finite() && limit.is_finite() && limit >= 0. && impulse.is_finite());
        Self {
            origin: origin.to_array(),
            kind: 1,
            direction: direction
                .try_normalize()
                .expect("invalid direction")
                .to_array(),
            limit,
            impulse: impulse.to_array(),
            index: batch,
        }
    }
    /// Push a global body at a world-space point or at its center of mass.
    pub fn direct(body: u32, point: Option<Vec3>, impulse: Vec3) -> Self {
        let origin = point.unwrap_or_default();
        assert!(origin.is_finite() && impulse.is_finite());
        Self {
            origin: origin.to_array(),
            kind: if point.is_some() { 2 } else { 3 },
            impulse: impulse.to_array(),
            index: body,
            ..Self::default()
        }
    }
}

/// Readback format for a ray hit. Both indices are global GPU slots.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayHitData {
    /// World-space distance along the normalized ray.
    pub distance: f32,
    /// Collider slot, or u32::MAX on a miss.
    pub collider: u32,
    /// Parent body slot, or u32::MAX on a miss.
    pub body: u32,
    next: u32,
    /// Homogeneous world-space point.
    pub point: [f32; 4],
}

struct Buffers {
    commands: wgpu::Buffer,
    hits: wgpu::Buffer,
    heads: wgpu::Buffer,
    grid: wgpu::Buffer,
    bounds: wgpu::Buffer,
    params: wgpu::Buffer,
}

/// Reusable GPU command and result storage for one device.
pub struct WebGpuQueries {
    index: wgpu::ComputePipeline,
    mark: wgpu::ComputePipeline,
    search: wgpu::ComputePipeline,
    neighborhoods: Option<(wgpu::Buffer, wgpu::Buffer)>,
    update: wgpu::ComputePipeline,
    cast: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    buffers: Option<Buffers>,
}

pub(super) fn buffer<T: khal::backend::DeviceValue>(buf: &GpuBuffer<T>) -> &wgpu::Buffer {
    match buf {
        GpuBuffer::WebGpu(b) => b,
        _ => panic!("expected WebGPU state"),
    }
}

pub(super) fn dispatch<const N: usize>(
    encoder: &mut wgpu::CommandEncoder,
    count: u32,
    gpu: &WebGpu,
    pipeline: &wgpu::ComputePipeline,
    buffers: [(u32, &wgpu::Buffer); N],
) {
    let entries = buffers.map(|(binding, b)| wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    });
    let group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("RBD query"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count, 1, 1);
    }
}

impl WebGpuQueries {
    /// Compile query pipelines. Requires at least 11 storage buffers per compute stage.
    pub fn new(gpu: &WebGpu) -> Self {
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Rigid body queries"),
                source: wgpu::ShaderSource::Wgsl(include_str!("ray.wgsl").into()),
            });
        let pipeline = |name| {
            gpu.device()
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            index: pipeline("index_bodies"),
            mark: pipeline("mark_active"),
            search: pipeline("within_radius"),
            neighborhoods: None,
            update: pipeline("update_bounds"),
            cast: pipeline("cast_ray"),
            apply: pipeline("apply_impulse"),
            buffers: None,
        }
    }

    /// Reserve storage before filling the command buffer from a compute pass.
    /// Returned storage remains valid until a larger reservation replaces it.
    pub fn reserve(&mut self, gpu: &WebGpu, state: &RbdState, count: u32) -> &wgpu::Buffer {
        use wgpu::BufferUsages as U;
        assert!(count > 0 && count <= gpu.device().limits().max_compute_workgroups_per_dimension);
        let bodies = u64::from(state.num_active_bodies) * u64::from(state.num_batches());
        let bytes = u64::from(state.num_active_colliders()) * u64::from(state.num_batches()) * 16;
        let bytes = bytes.max(16);
        let n = u64::from(count);
        if self.buffers.as_ref().is_none_or(|b| {
            b.bounds.size() < bytes || b.hits.size() < n * 32 || b.grid.size() < bodies * 8
        }) {
            let make = |label, size, usage| {
                gpu.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let cap = n
                .next_power_of_two()
                .max(self.buffers.as_ref().map_or(0, |b| b.hits.size() / 32));
            let head_bytes =
                (bodies.max(1) * 4).max(self.buffers.as_ref().map_or(0, |b| b.grid.size() / 2));
            self.buffers = Some(Buffers {
                commands: make("Impulse commands", cap * 48, U::STORAGE | U::COPY_DST),
                hits: make("Ray hits", cap * 32, U::STORAGE | U::COPY_SRC),
                heads: make(
                    "Impulse lists and ray index",
                    head_bytes + 4 + bytes * 3 / 4,
                    U::STORAGE | U::COPY_DST,
                ),
                grid: make("Spatial hash", head_bytes * 2, U::STORAGE | U::COPY_DST),
                bounds: make("Collider spheres", bytes, U::STORAGE),
                params: make("Query counts", 32, U::UNIFORM | U::COPY_DST),
            });
        }
        &self.buffers.as_ref().unwrap().commands
    }

    /// Submit CPU-originated commands in one bulk upload and one queue submission.
    pub fn submit(&mut self, gpu: &WebGpu, state: &RbdState, commands: &[ImpulseQuery]) {
        if commands.is_empty() {
            return;
        }
        let count = u32::try_from(commands.len()).unwrap();
        let input = self.reserve(gpu, state, count);
        gpu.queue()
            .write_buffer(input, 0, bytemuck::cast_slice(commands));
        self.execute(gpu, state, count);
    }

    /// Execute the first count reserved commands, including GPU-written commands.
    /// Balls, cuboids, capsules and convex polyhedra participate. Fixed bodies occlude.
    /// Results are in input order. Concurrent impulses on a body accumulate in GPU
    /// arrival order, so floating point rounding may differ between runs.
    pub fn execute(&self, gpu: &WebGpu, state: &RbdState, count: u32) {
        self.execute_with_bounds(
            gpu,
            state,
            count,
            count >= 32 && state.num_active_colliders() >= 256,
        );
    }

    /// Select broad phase explicitly for profiling and reference comparisons.
    pub fn execute_with_bounds(
        &self,
        gpu: &WebGpu,
        state: &RbdState,
        count: u32,
        accelerate: bool,
    ) {
        let b = self.buffers.as_ref().expect("reserve before execute");
        let bodies = state.num_active_bodies * state.num_batches();
        assert!(
            count > 0
                && count <= gpu.device().limits().max_compute_workgroups_per_dimension
                && u64::from(count) * 32 <= b.hits.size()
                && u64::from(bodies) * 8 <= b.grid.size()
        );
        let params = [
            count,
            state.num_active_colliders(),
            state.num_batches(),
            bodies,
            u32::from(accelerate),
            0,
            0,
            0,
        ];
        gpu.queue()
            .write_buffer(&b.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        let n = params[1] * params[2];
        assert!(u64::from(n) * 16 <= b.bounds.size());
        encoder.clear_buffer(&b.heads, 0, Some(u64::from(bodies.max(1)) * 4));
        if accelerate && n > 0 {
            encoder.clear_buffer(
                &b.heads,
                u64::from(bodies) * 4,
                Some((u64::from(n) + 1) * 4),
            );
            dispatch(
                &mut encoder,
                n.div_ceil(256),
                gpu,
                &self.update,
                [
                    (0, buffer(state.body_poses.buffer())),
                    (3, buffer(state.shapes.buffer())),
                    (4, buffer(state.collider_local_poses.buffer())),
                    (5, buffer(state.collider_parent.buffer())),
                    (7, &b.params),
                    (10, buffer(state.vertex_buffers.buffer())),
                    (6, buffer(state.collision_groups.buffer())),
                    (13, &b.bounds),
                    (12, &b.heads),
                ],
            );
        }
        dispatch(
            &mut encoder,
            count,
            gpu,
            &self.cast,
            [
                (0, buffer(state.body_poses.buffer())),
                (1, &b.hits),
                (2, &b.commands),
                (3, buffer(state.shapes.buffer())),
                (4, buffer(state.collider_local_poses.buffer())),
                (5, buffer(state.collider_parent.buffer())),
                (6, buffer(state.collision_groups.buffer())),
                (7, &b.params),
                (10, buffer(state.vertex_buffers.buffer())),
                (13, &b.bounds),
                (11, buffer(state.index_buffers.buffer())),
                (12, &b.heads),
            ],
        );
        dispatch(
            &mut encoder,
            count.div_ceil(64),
            gpu,
            &self.apply,
            [
                (0, buffer(state.body_poses.buffer())),
                (1, &b.hits),
                (2, &b.commands),
                (7, &b.params),
                (8, buffer(state.local_mprops.buffer())),
                (9, buffer(state.vels.buffer())),
                (12, &b.heads),
            ],
        );
        gpu.queue().submit([encoder.finish()]);
    }

    /// The first count RayHitData records are valid until the next submission or resize.
    pub fn hits(&self) -> Option<&wgpu::Buffer> {
        self.buffers.as_ref().map(|b| &b.hits)
    }
}

/// Find enabled bodies by world-space body origin, including the boundary.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RadiusQuery {
    center: [f32; 3],
    radius: f32,
    batch: u32,
    exclude: u32,
    padding: [u32; 2],
}

impl RadiusQuery {
    /// Optionally exclude the querying body's global slot.
    pub fn new(batch: u32, center: Vec3, radius: f32, exclude: Option<u32>) -> Self {
        assert!(center.is_finite() && radius.is_finite() && radius >= 0.);
        Self {
            center: center.to_array(),
            radius,
            batch,
            exclude: exclude.unwrap_or(u32::MAX),
            padding: [0; 2],
        }
    }
}

impl WebGpuQueries {
    /// Reserve input records and output rows for a GPU producer.
    pub fn reserve_radius(
        &mut self,
        gpu: &WebGpu,
        state: &RbdState,
        count: u32,
        capacity: u32,
    ) -> &wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.reserve(gpu, state, 1);
        assert!(count > 0 && count <= gpu.device().limits().max_compute_workgroups_per_dimension);
        let input = u64::from(count) * 32;
        let output = u64::from(count) * (u64::from(capacity) + 1) * 4;
        assert!(output <= gpu.device().limits().max_storage_buffer_binding_size);
        let make = |label, size, usage| {
            gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        if self
            .neighborhoods
            .as_ref()
            .is_none_or(|(a, b)| a.size() < input || b.size() < output)
        {
            let (a, b) = self
                .neighborhoods
                .as_ref()
                .map_or((0, 0), |(a, b)| (a.size(), b.size()));
            self.neighborhoods = Some((
                make("Radius commands", input.max(a), U::STORAGE | U::COPY_DST),
                make("Neighbors", output.max(b), U::STORAGE | U::COPY_SRC),
            ));
        }
        &self.neighborhoods.as_ref().unwrap().0
    }

    /// Output storage after reserve_radius, for binding downstream passes.
    pub fn neighbors(&self) -> Option<&wgpu::Buffer> {
        self.neighborhoods.as_ref().map(|(_, b)| b)
    }

    /// Return rows of capacity + 1 u32s. First word is total matches before
    /// truncation, followed by min(total, capacity) unique slots in arbitrary
    /// order. Trailing words are undefined. Consume before the next search.
    pub fn execute_radius(
        &self,
        gpu: &WebGpu,
        state: &RbdState,
        count: u32,
        capacity: u32,
    ) -> &wgpu::Buffer {
        self.search_radius(
            gpu,
            state,
            count,
            capacity,
            count >= 64 && state.num_active_bodies >= 1024,
        )
    }

    /// Explicit index selection for testing and workload tuning.
    pub fn search_radius(
        &self,
        gpu: &WebGpu,
        state: &RbdState,
        count: u32,
        capacity: u32,
        indexed: bool,
    ) -> &wgpu::Buffer {
        let (input, output) = self.neighborhoods.as_ref().expect("reserve_radius first");
        let b = self.buffers.as_ref().unwrap();
        let stride = state.num_batches();
        let bodies = state.num_active_bodies * stride;
        assert!(
            count > 0
                && u64::from(count) * 32 <= input.size()
                && u64::from(count) * (u64::from(capacity) + 1) * 4 <= output.size()
                && u64::from(bodies) * 8 <= b.grid.size()
        );
        let params = [
            count,
            state.num_active_colliders(),
            stride,
            bodies,
            u32::from(indexed && bodies > 0),
            capacity,
            0,
            0,
        ];
        gpu.queue()
            .write_buffer(&b.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        encoder.clear_buffer(&b.heads, 0, Some(u64::from(bodies.max(1)) * 4));
        if params[1] > 0 {
            dispatch(
                &mut encoder,
                (params[1] * stride).div_ceil(256),
                gpu,
                &self.mark,
                [
                    (5, buffer(state.collider_parent.buffer())),
                    (6, buffer(state.collision_groups.buffer())),
                    (7, &b.params),
                    (12, &b.heads),
                ],
            );
        }
        if params[4] != 0 {
            encoder.clear_buffer(&b.grid, 0, Some(u64::from(bodies) * 4));
            dispatch(
                &mut encoder,
                bodies.div_ceil(256),
                gpu,
                &self.index,
                [
                    (0, buffer(state.body_poses.buffer())),
                    (7, &b.params),
                    (12, &b.heads),
                    (16, &b.grid),
                ],
            );
        }
        dispatch(
            &mut encoder,
            count,
            gpu,
            &self.search,
            [
                (0, buffer(state.body_poses.buffer())),
                (7, &b.params),
                (12, &b.heads),
                (14, input),
                (15, output),
                (16, &b.grid),
            ],
        );
        gpu.queue().submit([encoder.finish()]);
        output
    }
}
