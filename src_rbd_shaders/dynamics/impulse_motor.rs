use super::ImpulseJoint;
use khal_std::glamx::UVec3;
use khal_std::macros::{spirv, spirv_bindgen};

/// Write one target per distinct, pre-enabled motor.
#[cfg(any(feature = "entry-points", not(target_arch = "spirv")))]
#[spirv_bindgen]
#[spirv(compute(threads(64)))]
pub fn gpu_scatter_impulse_targets(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] targets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] joints: &mut [ImpulseJoint],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] slots: &[u32],
    #[spirv(uniform, descriptor_set = 0, binding = 3)] count: &u32,
    #[spirv(uniform, descriptor_set = 0, binding = 4)] axis: &u32,
) {
    if id.x < *count {
        let i = id.x as usize;
        joints[slots[i] as usize].data.motors[*axis as usize].target_pos = targets[i];
    }
}
