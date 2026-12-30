struct Pose { q:vec4f, t:vec4f }
struct Shape { a:vec4f, b:vec4f, c:vec4f }
struct Groups { memberships:u32, filter_mask:u32, mode:u32 }
struct Mass { frame:vec4f, principal:vec4f, inverse:vec4f, com:vec4f }
struct Velocity { linear:vec4f, angular:vec4f }
struct Ray { origin:vec3f, kind:u32, direction:vec3f, limit:f32, impulse:vec3f, index:u32 }
struct Hit { distance:f32, collider:u32, body:u32, next:u32, point:vec4f }
struct Counts { commands:u32, colliders:u32, stride:u32, bodies:u32 }
@group(0) @binding(0) var<storage,read> poses:array<Pose>;
@group(0) @binding(1) var<storage,read_write> hits:array<Hit>;
@group(0) @binding(2) var<storage,read> commands:array<Ray>;
var<private> ray:Ray;
@group(0) @binding(3) var<storage,read> shapes:array<Shape>;
@group(0) @binding(4) var<storage,read> locals:array<Pose>;
@group(0) @binding(5) var<storage,read> parents:array<u32>;
@group(0) @binding(6) var<storage,read> groups:array<Groups>;
@group(0) @binding(7) var<uniform> counts:Counts;
@group(0) @binding(12) var<storage,read_write> heads:array<atomic<u32>>;
@group(0) @binding(8) var<storage,read> masses:array<Mass>;
@group(0) @binding(9) var<storage,read_write> velocities:array<Velocity>;

fn rotate(q:vec4f,v:vec3f)->vec3f {
    return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}
fn inverse_rotate(q:vec4f,v:vec3f)->vec3f {
    return rotate(vec4f(-q.xyz,q.w),v);
}
const MISS = 0xffffffffu;
fn sphere(o:vec3f,d:vec3f,r:f32)->f32 {
    let c=dot(o,o)-r*r;
    if c<=0. {return 0.;}
    let b=dot(o,d);
    let disc=b*b-c;
    if b>=0. || disc<0. {return -1.;}
    return -b-sqrt(disc);
}
fn cuboid(o:vec3f,d:vec3f,h:vec3f)->f32 {
    var near=0.;
    var far=ray.limit;
    for(var i=0u;i<3u;i++){
        if d[i]==0. {
            if abs(o[i])>h[i] {return -1.;}
        } else {
            let a=(-h[i]-o[i])/d[i];
            let b=(h[i]-o[i])/d[i];
            near=max(near,min(a,b));
            far=min(far,max(a,b));
        }
    }
    return select(-1.,near,near<=far);
}
fn capsule(o:vec3f,d:vec3f,axis:vec3f,r:f32)->f32 {
    let len=length(axis);
    if len==0. {return sphere(o,d,r);}
    let n=axis/len;
    let y=dot(o,n);
    let dy=dot(d,n);
    let x=o-y*n;
    let v=d-dy*n;
    let a=dot(v,v);
    let b=dot(x,v);
    let c=dot(x,x)-r*r;
    if c<=0. && y>=0. && y<=len {return 0.;}
    var t=sphere(o,d,r);
    let end=sphere(o-axis,d,r);
    if end>=0. && (t<0. || end<t) {t=end;}
    let disc=b*b-a*c;
    if a>0. && disc>=0. {
        let side=(-b-sqrt(disc))/a;
        let h=y+side*dy;
        if side>=0. && h>=0. && h<=len && (t<0. || side<t) {t=side;}
    }
    return t;
}
@group(0) @binding(10) var<storage, read> vertices: array<vec4f>;
@group(0) @binding(11) var<storage, read> indices: array<u32>;

// Clip the ray interval by each outward-facing half-space. Nexus stores
// one oriented triangle per supporting plane, including polygonal faces.
fn convex(s: Shape, o: vec3f, d: vec3f) -> f32 {
    let base = bitcast<u32>(s.a.x);
    let faces = bitcast<vec2u>(s.b.xy);
    var near = 0.;
    var far = ray.limit;
    for (var i = faces.x; i < faces.y; i += 3u) {
        let a = vertices[base + indices[i]].xyz;
        let b = vertices[base + indices[i + 1u]].xyz;
        let c = vertices[base + indices[i + 2u]].xyz;
        let normal = cross(b - a, c - a);
        let distance = dot(a - o, normal);
        let slope = dot(d, normal);
        if slope < 0. {
            near = max(near, distance / slope);
        } else if slope > 0. {
            far = min(far, distance / slope);
        } else if distance < 0. {
            return -1.;
        }
        if near > far { return -1.; }
    }
    return near;
}

fn intersect(s:Shape,o:vec3f,d:vec3f)->f32 {
    // Shape tags and payloads from shaders::shapes::Shape.
    switch bitcast<u32>(s.a.w) {
        case 0u: {return sphere(o,d,s.a.x);}
        case 1u: {return cuboid(o,d,s.a.xyz);}
        case 2u: {return capsule(o-s.a.xyz,d,s.b.xyz-s.a.xyz,s.b.w);}
        case 7u: {return convex(s,o,d);}
        default: {return -1.;}
    }
}
struct Candidate { t:f32, index:u32 }
var<workgroup> best:array<Candidate,256>;
fn nearest(a:Candidate,b:Candidate)->Candidate {
    if b.t<a.t || (b.t==a.t && b.index<a.index) {return b;}
    return a;
}
@compute @workgroup_size(256)
fn cast_ray(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3u) {
    let id=group.x;
    ray=commands[id];
    let n=select(0u,counts.colliders,ray.kind==1u && ray.index<counts.stride);
    var result=Candidate(ray.limit,MISS);
    for(var i=lane;i<n;i+=256u){
        let k=i*counts.stride+ray.index;
        if groups[k].memberships==0u {continue;}
        let p=poses[parents[k]];
        let l=locals[k];
        let o=inverse_rotate(l.q,inverse_rotate(p.q,ray.origin-p.t.xyz)-l.t.xyz);
        let d=inverse_rotate(l.q,inverse_rotate(p.q,ray.direction));
        let t=intersect(shapes[k],o,d);
        if t>=0. {result=nearest(result,Candidate(t,k));}
    }
    best[lane]=result;
    for(var width=128u;width>0u;width/=2u){
        workgroupBarrier();
        if lane<width {best[lane]=nearest(best[lane],best[lane+width]);}
    }
    if lane==0u {
        let k=best[0].index;
        var hit=Hit(best[0].t,k,MISS,0u,vec4f(0.));
        if k!=MISS {
            hit.body=parents[k];
            hit.point=vec4f(ray.origin+hit.distance*ray.direction,1.);
        } else if (ray.kind==2u || ray.kind==3u) && ray.index<counts.bodies {
            hit.body=ray.index;
            hit.point=vec4f(ray.origin,1.);
        }
        // One-based links allow a single buffer clear to reset every list.
        if hit.body!=MISS && any(ray.impulse!=vec3f(0.)) {
            hit.next=atomicExchange(&heads[hit.body],id+1u);
        }
        hits[id]=hit;
    }
}

// Only the head writes its body's velocity. A separate dispatch guarantees
// every link is visible even if many workgroups hit the same body.
@compute @workgroup_size(64)
fn apply_impulse(@builtin(global_invocation_id) gid:vec3u){
    let id=gid.x;
    if id>=counts.commands {return;}
    let i=hits[id].body;
    if i==MISS || atomicLoad(&heads[i])!=id+1u {return;}
    let m=masses[i];
    let p=poses[i];
    let center=p.t.xyz+rotate(p.q,m.com.xyz);
    var impulse=vec3f(0.);
    var torque=vec3f(0.);
    var link=id+1u;
    while link!=0u {
        let cmd=commands[link-1u];
        let hit=hits[link-1u];
        impulse+=cmd.impulse;
        if cmd.kind!=3u {
            torque+=cross(hit.point.xyz-center,cmd.impulse);
        }
        link=hit.next;
    }
    let local=inverse_rotate(m.frame,inverse_rotate(p.q,torque));
    let dw=rotate(p.q,rotate(m.frame,m.principal.xyz*local));
    velocities[i].linear+=vec4f(m.inverse.xyz*impulse,0.);
    velocities[i].angular+=vec4f(dw,0.);
}
