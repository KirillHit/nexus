#![cfg(all(feature = "webgpu", feature = "rbd"))]

use khal::backend::{Backend, GpuBackend, WebGpu};
use nexus3d::prelude::{NexusCapacities, NexusPipeline, NexusState, RbdCoupling};
use nexus3d::rbd::pipeline::{ImpulseQuery, RadiusQuery, WebGpuQueries};
use rapier3d::prelude::{ColliderBuilder, InteractionGroups, RigidBodyBuilder, Vec3};
use std::time::Instant;

#[test]
#[ignore = "requires WebGPU"]
fn moving_queries() {
    pollster::block_on(async {
        let limits = khal::re_exports::wgpu::Limits {
            max_storage_buffers_per_shader_stage: 11,
            ..Default::default()
        };
        let gpu = WebGpu::new(Default::default(), limits).await.unwrap();
        let mut queries = WebGpuQueries::new(&gpu);
        let backend = GpuBackend::WebGpu(gpu);
        let GpuBackend::WebGpu(gpu) = &backend else {
            unreachable!()
        };
        let mut caps = NexusCapacities::default();
        caps.rbd.collisions_capacity = 131072;
        let mut state = NexusState::new(caps);
        let mut handles = Vec::new();
        for i in 0..65536 {
            let p = Vec3::new((i % 256) as f32 - 128., 4., (i / 256) as f32 - 128.);
            let mut shape = match i % 3 {
                0 => ColliderBuilder::ball(0.23),
                1 => ColliderBuilder::cuboid(0.22, 0.3, 0.22),
                _ => ColliderBuilder::capsule_x(0.15, 0.1),
            };
            if i == 0 {
                shape = shape.collision_groups(InteractionGroups::none());
            }
            handles.push(
                state.insert_rigid_body(
                    RigidBodyBuilder::dynamic()
                        .translation(p)
                        .linvel(Vec3::X * 0.6)
                        .angvel(Vec3::Y)
                        .build(),
                    shape.build(),
                    RbdCoupling::None,
                ),
            );
        }
        state.finalize(&backend).await.unwrap();
        let slot = |i: usize| state.rigid_body_gpu_index(0, handles[i]).unwrap();
        let disabled = slot(0);
        let special = std::array::from_fn::<_, 6, _>(slot);
        let center = slot(128 * 256 + 128);
        let mut pipeline = NexusPipeline::default();
        let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut previous = None;
        for step in 0..22 {
            if step > 0 {
                pipeline.simulate(&backend, &mut state, None).await.unwrap();
            }
            let poses = state.read_rigid_body_poses(&backend).await;
            let p = poses[center as usize].translation;
            assert_ne!(previous, Some(p));
            previous = Some(p);
            let rbd = state.rbd.as_ref().unwrap();
            let rays: Vec<_> = (0..1024)
                .map(|i| {
                    // Include grid boundaries, zero-length rays, disabled slots,
                    // large shapes, and both sides of the traversal cutoff.
                    if i < 6 {
                        let point = poses[special[i] as usize].translation;
                        let limit = [0., 0., 128., 129., 8., 128.][i];
                        let start = if i < 2 { point } else { point - Vec3::X * 0.5 };
                        return ImpulseQuery::ray(0, start, Vec3::X, limit, Vec3::ZERO);
                    }
                    let origin = Vec3::new((i % 32) as f32 - 16., 12., (i / 32) as f32 - 16.);
                    let d = match i % 4 {
                        0 => Vec3::NEG_Y,
                        1 => Vec3::Y,
                        2 => Vec3::new(0.02, -1., 0.01),
                        _ => Vec3::new(-0.2, -1., 0.3),
                    };
                    ImpulseQuery::ray(0, origin, d, 20., Vec3::ZERO)
                })
                .collect();
            gpu.queue().write_buffer(
                queries.reserve(gpu, rbd, 1024),
                0,
                bytemuck::cast_slice(&rays),
            );
            let mut results = Vec::new();
            for mode in [step % 2, 1 - step % 2] {
                let start = Instant::now();
                queries.execute_with_bounds(gpu, rbd, 1024, mode == 1);
                let data = gpu
                    .slow_read_vec::<u32>(queries.hits().unwrap())
                    .await
                    .unwrap();
                if step >= 2 {
                    samples[mode].push(start.elapsed().as_secs_f64() * 1000.);
                }
                assert!(data.as_chunks::<8>().0.iter().any(|h| h[1] != u32::MAX));
                assert!(data.as_chunks::<8>().0.iter().any(|h| h[1] == u32::MAX));
                results.push(data);
            }
            assert!(results[0] == results[1], "ray mismatch on step {step}");
            if step == 2 {
                let searches: Vec<_> = poses
                    .iter()
                    .take(5000)
                    .map(|p| RadiusQuery::new(0, p.translation, 1.9, None))
                    .collect();
                let input = queries.reserve_radius(gpu, rbd, 5000, 16);
                gpu.queue()
                    .write_buffer(input, 0, bytemuck::cast_slice(&searches));
                let mut reference = None;
                for indexed in [false, true] {
                    let mut times = Vec::new();
                    for pass in 0..12 {
                        let start = Instant::now();
                        let output = queries.search_radius(gpu, rbd, 5000, 16, indexed);
                        let mut data = gpu.slow_read_vec::<u32>(output).await.unwrap();
                        if pass >= 2 {
                            times.push(start.elapsed().as_secs_f64() * 1000.);
                        }
                        for row in data.as_chunks_mut::<17>().0 {
                            let n = row[0] as usize;
                            assert!(n <= 16);
                            row[1..1 + n].sort_unstable();
                            row[1 + n..].fill(0);
                        }
                        if let Some(other) = &reference {
                            assert!(&data == other);
                        } else {
                            reference = Some(data);
                        }
                    }
                    times.sort_by(f64::total_cmp);
                    println!(
                        "5000 searches grid={indexed} ms median={} p95={}",
                        times[5], times[9]
                    );
                }
            }
            let cases = [
                (p, 4.35, Some(center)),
                (p, 0., None),
                (poses[disabled as usize].translation, 0.1, None),
            ];
            let searches = cases.map(|(point, r, exclude)| RadiusQuery::new(0, point, r, exclude));
            for cap in [128u32, 3, 0] {
                let input = queries.reserve_radius(gpu, rbd, 3, cap);
                gpu.queue()
                    .write_buffer(input, 0, bytemuck::cast_slice(&searches));
                let start = Instant::now();
                let output = queries.search_radius(gpu, rbd, 3, cap, step % 2 == 0);
                let data = gpu.slow_read_vec::<u32>(output).await.unwrap();
                if step >= 2 && cap == 128 {
                    samples[2].push(start.elapsed().as_secs_f64() * 1000.);
                }
                let start = Instant::now();
                for ((point, r, exclude), row) in
                    cases.iter().zip(data.chunks_exact(cap as usize + 1))
                {
                    let expected: Vec<_> = poses
                        .iter()
                        .enumerate()
                        .filter_map(|(i, pose)| {
                            let slot = i as u32;
                            (slot != disabled
                                && Some(slot) != *exclude
                                && pose.translation.distance_squared(*point) <= r * r)
                                .then_some(slot)
                        })
                        .collect();
                    assert_eq!(row[0] as usize, expected.len());
                    let n = row[0].min(cap) as usize;
                    let mut actual = row[1..1 + n].to_vec();
                    actual.sort_unstable();
                    actual.dedup();
                    assert_eq!(actual.len(), n);
                    assert!(actual.iter().all(|slot| expected.contains(slot)));
                }
                if step >= 2 && cap == 128 {
                    samples[3].push(start.elapsed().as_secs_f64() * 1000.);
                }
            }
        }
        for (mode, times) in samples.iter_mut().enumerate() {
            times.sort_by(f64::total_cmp);
            println!(
                "{} ms median={} p95={}",
                [
                    "rays full + readback",
                    "rays bounds + readback",
                    "radius + readback",
                    "CPU radius reference + validation"
                ][mode],
                (times[9] + times[10]) / 2.,
                times[18]
            );
        }
    });
}
