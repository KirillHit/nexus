struct Pose { q:vec4f, t:vec4f }
struct Velocity { v:vec4f, w:vec4f }
struct Local { frame:vec4f, inertia:vec4f, inv:vec4f, com:vec4f }
struct World { inertia:mat4x4f, inv:vec4f, com:vec4f }
struct Groups { membership:u32, filter_mask:u32, mode:u32 }
struct Initial { pose:Pose, vel:Velocity, local:Local, world:World }
struct Joint { a:u32,b:u32, padding:vec2u, frames:array<u32,16>, axes:vec4u, params:array<u32,60> }
struct Action { offset:vec3f, kind:u32 }
struct Counts { bodies:u32, colliders:u32, joints:u32, reduced_filter:u32 }
@group(0) @binding(0) var<uniform> n:Counts;
@group(0) @binding(1) var<storage,read> actions:array<Action>;
@group(0) @binding(2) var<storage,read_write> poses:array<Pose>;
@group(0) @binding(3) var<storage,read_write> vels:array<Velocity>;
@group(0) @binding(4) var<storage,read_write> locals:array<Local>;
@group(0) @binding(5) var<storage,read_write> worlds:array<World>;
@group(0) @binding(6) var<storage,read_write> initial:array<Initial>;
@group(0) @binding(7) var<storage,read_write> groups:array<Groups>;
@group(0) @binding(8) var<storage,read> parents:array<u32>;
@group(0) @binding(9) var<storage,read_write> filters:array<Groups>;
@group(0) @binding(10) var<storage,read_write> joints:array<Joint>;
@group(0) @binding(11) var<storage,read_write> rest:array<Joint>;
// High bit marks one step of translation-only simulation. The remaining
// bits name the root, including on the root itself.
const PROXY=0x80000000u;
struct Frozen { translation:vec4f, local:Local, world:World }
@group(0) @binding(12) var<storage,read_write> frozen:array<Frozen>;
@group(0) @binding(13) var<storage,read_write> colliders:array<Pose>;
@compute @workgroup_size(128)
fn snapshot(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i<n.bodies {initial[i]=Initial(poses[i],vels[i],locals[i],worlds[i]);}
    if i<n.colliders {filters[i]=groups[i];}
}
@compute @workgroup_size(128)
fn snapshot_joints(@builtin(global_invocation_id) id:vec3u){
    if id.x<n.joints {rest[id.x]=joints[id.x];}
}
@compute @workgroup_size(128)
fn reset(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i<n.colliders {
        let k=actions[parents[i]].kind;
        if k>=PROXY && k-PROXY!=parents[i] {
            // Keep memberships for scene queries, suppress solver contacts.
            groups[i].filter_mask=0u;
        }
        else if k==1u {groups[i]=Groups();}
        else if k==3u {groups[i].filter_mask=filters[i].filter_mask & n.reduced_filter;}
        else if k==2u || k==4u {groups[i]=filters[i];}
    }
    if i>=n.bodies {return;}
    let cmd=actions[i];
    if cmd.kind>=PROXY {
        frozen[i]=Frozen(poses[i].t,locals[i],worlds[i]);
        locals[i].inertia=vec4f(0.);
        worlds[i].inertia=mat4x4f();
        vels[i].w=vec4f(0.);
        if cmd.kind-PROXY!=i {
            locals[i].inv=vec4f(0.);
            worlds[i].inv=vec4f(0.);
            vels[i].v=vec4f(0.);
        }
    } else if cmd.kind==1u || cmd.kind==2u {
        let t=initial[i];
        let delta=vec4f(cmd.offset,0.);
        poses[i]=Pose(t.pose.q,t.pose.t+delta);
        locals[i]=t.local;
        worlds[i]=World(t.world.inertia,t.world.inv,t.world.com+delta);
        vels[i]=t.vel;
        if cmd.kind==1u {
            locals[i].inv=vec4f(0.);
            locals[i].inertia=vec4f(0.);
            worlds[i].inv=vec4f(0.);
            worlds[i].inertia=mat4x4f();
            vels[i]=Velocity();
        }
    }
}
@compute @workgroup_size(128)
fn reset_joints(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i>=n.joints {return;}
    let a=actions[rest[i].a].kind;
    let b=actions[rest[i].b].kind;
    if a>=PROXY || b>=PROXY || a==1u || b==1u {joints[i].axes=vec4u(0u);}
    else if a==2u || b==2u {joints[i]=rest[i];}
    else if a==3u || b==3u {joints[i].axes.z=0u;}
    else if a==4u || b==4u {joints[i].axes=rest[i].axes;}
}

// No follower writes a root pose or velocity. All readers see the same
// integrated root. Restore mass before ray impulses on the next step.
@compute @workgroup_size(128)
fn finish_proxy(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i<n.colliders {
        let body=parents[i];
        let k=actions[body].kind;
        if k>=PROXY && k-PROXY!=body {
            let root=k-PROXY;
            colliders[i].t+=poses[root].t-frozen[root].translation;
        }
    }
    if i>=n.bodies || actions[i].kind<PROXY {return;}
    let root=actions[i].kind-PROXY;
    let delta=poses[root].t-frozen[root].translation;
    locals[i]=frozen[i].local;
    worlds[i]=frozen[i].world;
    worlds[i].com+=delta;
    if root!=i {
        poses[i].t=frozen[i].translation+delta;
        vels[i]=vels[root];
    }
}
