use super::{
    RbdState,
    ray::{buffer, dispatch},
};
use khal::{backend::WebGpu, re_exports::wgpu};

/// GPU reset templates for one impulse world. Recreate after topology changes.
/// Commands are indexed by global body slot. Apply only between solver steps.
pub struct ImpulsePool {
    actions: wgpu::Buffer,
    params: wgpu::Buffer,
    initial: wgpu::Buffer,
    filters: wgpu::Buffer,
    rest: wgpu::Buffer,
    frozen: wgpu::Buffer,
    finish: wgpu::ComputePipeline,
    reset: wgpu::ComputePipeline,
    joints: wgpu::ComputePipeline,
    counts: [u32; 4],
    poses: wgpu::Buffer,
}
impl ImpulsePool {
    /// Capture pristine poses, velocities, mass properties, groups and joint drives.
    pub fn new(gpu: &WebGpu, s: &RbdState, reduced_filter: u32) -> Self {
        use wgpu::BufferUsages as U;
        assert_eq!(s.num_batches(), 1);
        let counts = [
            s.num_active_bodies,
            s.num_active_colliders(),
            s.joints.num_active_joints(),
            reduced_filter,
        ];
        let [b, c, j, _] = counts;
        assert!(b > 0);
        let make = |label, size: u64, usage| {
            gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Impulse pool"),
                source: wgpu::ShaderSource::Wgsl(include_str!("pool.wgsl").into()),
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
        let pool = Self {
            actions: make("Body actions", b as u64 * 16, U::STORAGE | U::COPY_DST),
            params: make("Pool counts", 16, U::UNIFORM | U::COPY_DST),
            initial: make("Spawn templates", b as u64 * 224, U::STORAGE),
            filters: make("Collision templates", c as u64 * 12, U::STORAGE),
            rest: make("Joint templates", j as u64 * 336, U::STORAGE),
            frozen: make("Frozen body state", b as u64 * 176, U::STORAGE),
            finish: pipeline("finish_proxy"),
            reset: pipeline("reset"),
            joints: pipeline("reset_joints"),
            counts,
            poses: buffer(s.body_poses.buffer()).clone(),
        };
        gpu.queue()
            .write_buffer(&pool.params, 0, bytemuck::cast_slice(&counts));
        let mut e = gpu.device().create_command_encoder(&Default::default());
        dispatch(
            &mut e,
            b.max(c).div_ceil(128),
            gpu,
            &pipeline("snapshot"),
            [
                (0, &pool.params),
                (2, &pool.poses),
                (3, buffer(s.vels.buffer())),
                (4, buffer(s.local_mprops.buffer())),
                (5, buffer(s.mprops.buffer())),
                (6, &pool.initial),
                (7, buffer(s.collision_groups.buffer())),
                (9, &pool.filters),
            ],
        );
        if j > 0 {
            dispatch(
                &mut e,
                j.div_ceil(128),
                gpu,
                &pipeline("snapshot_joints"),
                [
                    (0, &pool.params),
                    (10, buffer(s.joints.joints.buffer())),
                    (11, &pool.rest),
                ],
            );
        }
        gpu.queue().submit([e.finish()]);
        pool
    }
    /// One (translation: vec3f, kind: u32) per body. 0 unchanged, 1 park,
    /// 2 restore, 3 mask contacts and suspend drives, 4 restore groups. Park entire joint
    /// trees for at least one solver step before restoring. Rewrite each tick.
    /// For translation-only simulation write 0x80000000 | root_slot to every
    /// member of a disjoint tree (including its root) each step. Only the root
    /// retains contacts and linear inertia. Use two-way collision groups.
    /// Call finish_proxy after each such step and wake with 4 on the whole tree.
    pub fn actions(&self) -> &wgpu::Buffer {
        &self.actions
    }
    /// Record after the command producer, before physics.
    pub fn encode(&self, gpu: &WebGpu, s: &RbdState, e: &mut wgpu::CommandEncoder) {
        assert_eq!(&self.poses, buffer(s.body_poses.buffer()));
        let [b, c, j, _] = self.counts;
        dispatch(
            e,
            b.max(c).div_ceil(128),
            gpu,
            &self.reset,
            [
                (0, &self.params),
                (1, &self.actions),
                (2, &self.poses),
                (3, buffer(s.vels.buffer())),
                (4, buffer(s.local_mprops.buffer())),
                (5, buffer(s.mprops.buffer())),
                (6, &self.initial),
                (7, buffer(s.collision_groups.buffer())),
                (8, buffer(s.collider_parent.buffer())),
                (9, &self.filters),
                (12, &self.frozen),
            ],
        );
        if j > 0 {
            dispatch(
                e,
                j.div_ceil(128),
                gpu,
                &self.joints,
                [
                    (0, &self.params),
                    (1, &self.actions),
                    (10, buffer(s.joints.joints.buffer())),
                    (11, &self.rest),
                ],
            );
        }
    }
    /// Complete a translation-only step before rendering or querying the world.
    pub fn finish_proxy(&self, gpu: &WebGpu, s: &RbdState, e: &mut wgpu::CommandEncoder) {
        assert_eq!(&self.poses, buffer(s.body_poses.buffer()));
        let [b, c, _, _] = self.counts;
        dispatch(
            e,
            b.max(c).div_ceil(128),
            gpu,
            &self.finish,
            [
                (0, &self.params),
                (1, &self.actions),
                (2, &self.poses),
                (3, buffer(s.vels.buffer())),
                (4, buffer(s.local_mprops.buffer())),
                (5, buffer(s.mprops.buffer())),
                (8, buffer(s.collider_parent.buffer())),
                (12, &self.frozen),
                (13, buffer(s.collider_world_poses.buffer())),
            ],
        );
    }
}
const _: () = {
    assert!(size_of::<crate::shaders::dynamics::ImpulseJoint>() == 336);
    assert!(size_of::<crate::WorldMassProperties>() == 96);
};
