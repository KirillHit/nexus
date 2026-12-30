struct Pose { q:vec4f, t:vec4f }
struct Shape { a:vec4f, b:vec4f, c:vec4f }
struct Groups { memberships:u32, filter_mask:u32, mode:u32 }
struct Mass { frame:vec4f, principal:vec4f, inverse:vec4f, com:vec4f }
struct Velocity { linear:vec4f, angular:vec4f }
struct Ray { origin:vec3f, kind:u32, direction:vec3f, limit:f32, impulse:vec3f, index:u32 }
struct Hit { distance:f32, collider:u32, body:u32, next:u32, point:vec4f }
struct Counts { commands:u32, colliders:u32, stride:u32, bodies:u32, accelerate:u32, capacity:u32 }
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
fn test_collider(k:u32,previous:Candidate)->Candidate {
    if groups[k].memberships==0u {return previous;}
    if counts.accelerate!=0u {
        let b=bounds[k];
        let delta=b.xyz-ray.origin;
        let closest=clamp(dot(delta,ray.direction),0.,ray.limit);
        let offset=delta-closest*ray.direction;
        // Allow for cancellation at long range and near tangent hits.
        let r=b.w+0.001*(1.+closest);
        if b.w<0. || dot(offset,offset)>r*r {return previous;}
    }
    let p=poses[parents[k]];
    let l=locals[k];
    let o=inverse_rotate(l.q,inverse_rotate(p.q,ray.origin-p.t.xyz)-l.t.xyz);
    let d=inverse_rotate(l.q,inverse_rotate(p.q,ray.direction));
    let t=intersect(shapes[k],o,d);
    if t>=0. {return nearest(previous,Candidate(t,k));}
    return previous;
}
// heads layout: impulse heads, oversized count, cell heads, links, oversized IDs.
// The three trailing arrays each have one slot per collider across batches.
var<workgroup> nearest_bits:atomic<u32>;
fn ray_bucket(c:vec3i)->u32 {
    return counts.bodies+1u+hash_cell(c)%(counts.colliders*counts.stride);
}
fn large_slot(i:u32)->u32 {return ray_link(counts.colliders*counts.stride+i);}
fn ray_link(k:u32)->u32 {return counts.bodies+1u+counts.colliders*counts.stride+k;}
@compute @workgroup_size(256)
fn cast_ray(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3u) {
    let id=group.x;
    ray=commands[id];
    let n=select(0u,counts.colliders,ray.kind==1u && ray.index<counts.stride);
    var result=Candidate(ray.limit,MISS);
    if n>0u && counts.accelerate!=0u && ray.limit<=128. && all(abs(ray.origin)<vec3f(65536.)) {
        // Oversized shapes have their own dense list, no per-cell capacity.
        let large=atomicLoad(&heads[counts.bodies]);
        for(var i=lane;i<large;i+=256u){
            let k=atomicLoad(&heads[large_slot(i)]);
            if k%counts.stride==ray.index {result=test_collider(k,result);}
        }
        // Each one-metre segment expanded by the maximum small sphere radius
        // plus rounding margin spans at most three cells on each axis.
        let segments=max(1u,u32(ceil(ray.limit)));
        for(var i=lane;i<segments*27u;i+=256u){
            let t=f32(i/27u);
            // Zero means no hit. Complemented positive floats order nearer hits
            // first. A stale bound only schedules extra work, ties still reduce.
            let bits=atomicLoad(&nearest_bits);
            if bits!=0u && t>bitcast<f32>(~bits)+0.01 {break;}
            let a=ray.origin+t*ray.direction;
            let b=ray.origin+min(t+1.,ray.limit)*ray.direction;
            let c=cell(min(a,b)-0.49)+vec3i(vec3u(i%3u,(i/3u)%3u,(i/9u)%3u));
            if any(c>cell(max(a,b)+0.49)){continue;}
            var link=atomicLoad(&heads[ray_bucket(c)]);
            while link!=0u {
                let k=link-1u;
                if k%counts.stride==ray.index && all(cell(bounds[k].xyz)==c) {
                    result=test_collider(k,result);
                }
                link=atomicLoad(&heads[ray_link(k)]);
            }
            if result.index!=MISS {atomicMax(&nearest_bits,~bitcast<u32>(abs(result.t)));}
        }
    } else {
        for(var i=lane;i<n;i+=256u){
            result=test_collider(i*counts.stride+ray.index,result);
        }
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

// Refresh from current poses, including queries before the first physics step.
@group(0) @binding(13) var<storage,read_write> bounds:array<vec4f>;
@compute @workgroup_size(256)
fn update_bounds(@builtin(global_invocation_id) gid:vec3u) {
    let k=gid.x;
    if k>=counts.colliders*counts.stride || groups[k].memberships==0u {return;}
    let s=shapes[k];
    let p=poses[parents[k]];
    let l=locals[k];
    var center=vec3f(0.);
    var radius=-1.;
    switch bitcast<u32>(s.a.w) {
        case 0u: {radius=s.a.x;}
        case 1u: {radius=length(s.a.xyz);}
        case 2u: {
            center=(s.a.xyz+s.b.xyz)*0.5;
            radius=length(s.b.xyz-s.a.xyz)*0.5+s.b.w;
        }
        case 7u: {
            let range=bitcast<vec2u>(s.a.xy);
            var squared=0.;
            for(var i=range.x;i<range.y;i++){
                let v=vertices[i].xyz;
                squared=max(squared,dot(v,v));
            }
            radius=sqrt(squared);
        }
        default: {}
    }
    let world=p.t.xyz+rotate(p.q,l.t.xyz+rotate(l.q,center));
    bounds[k]=vec4f(world,radius);
    if radius<0. {return;}
    if radius>0.35 {
        let i=atomicAdd(&heads[counts.bodies],1u);
        atomicStore(&heads[large_slot(i)],k);
    } else {
        let prev=atomicExchange(&heads[ray_bucket(cell(world))],k+1u);
        atomicStore(&heads[ray_link(k)],prev);
    }
}

// A compound body participates once if any collider is enabled.
@compute @workgroup_size(256)
fn mark_active(@builtin(global_invocation_id) gid:vec3u) {
    let k=gid.x;
    if k<counts.colliders*counts.stride && groups[k].memberships!=0u {
        atomicStore(&heads[parents[k]],1u);
    }
}

struct Neighborhood { center:vec3f, radius:f32, batch:u32, exclude:u32, padding:vec2u }
@group(0) @binding(14) var<storage,read> neighborhoods:array<Neighborhood>;
@group(0) @binding(15) var<storage,read_write> neighbors:array<u32>;
var<workgroup> found:atomic<u32>;

// First N words are one-based bucket heads, followed by N links. No cell
// occupancy limit. Verify cell coordinates when hashes collide.
@group(0) @binding(16) var<storage,read_write> grid:array<atomic<u32>>;
fn cell(p:vec3f)->vec3i { return vec3i(floor(p)); }
fn bucket(c:vec3i)->u32 {return hash_cell(c)%counts.bodies;}
fn hash_cell(c:vec3i)->u32 {
    let v=bitcast<vec3u>(c)*vec3u(73856093,19349663,83492791);
    return v.x^v.y^v.z;
}
@compute @workgroup_size(256)
fn index_bodies(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x;
    if i<counts.bodies && atomicLoad(&heads[i])!=0u {
        let prev=atomicExchange(&grid[bucket(cell(poses[i].t.xyz))],i+1u);
        atomicStore(&grid[counts.bodies+i],prev);
    }
}
fn test_neighbor(slot:u32,q:Neighborhood,base:u32){
    let delta=poses[slot].t.xyz-q.center;
    if slot!=q.exclude && dot(delta,delta)<=q.radius*q.radius {
        let j=atomicAdd(&found,1u);
        if j<counts.capacity {neighbors[base+1u+j]=slot;}
    }
}
@compute @workgroup_size(256)
fn within_radius(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3u) {
    let q=neighborhoods[group.x];
    let base=group.x*(counts.capacity+1u);
    if q.batch<counts.stride && q.radius>=0. {
        if counts.accelerate!=0u && q.radius<=4. && all(abs(q.center)<vec3f(1e8)) {
            let lo=cell(q.center-q.radius);
            let size=vec3u(cell(q.center+q.radius)-lo)+1u;
            for(var i=lane;i<size.x*size.y*size.z;i+=256u){
                let c=lo+vec3i(vec3u(i%size.x,(i/size.x)%size.y,i/(size.x*size.y)));
                var link=atomicLoad(&grid[bucket(c)]);
                while link!=0u {
                    let slot=link-1u;
                    if slot%counts.stride==q.batch && all(cell(poses[slot].t.xyz)==c){
                        test_neighbor(slot,q,base);
                    }
                    link=atomicLoad(&grid[counts.bodies+slot]);
                }
            }
        } else {
            for(var i=lane;i<counts.bodies/counts.stride;i+=256u){
                let slot=i*counts.stride+q.batch;
                if atomicLoad(&heads[slot])!=0u {test_neighbor(slot,q,base);}
            }
        }
    }
    workgroupBarrier();
    if lane==0u {neighbors[base]=atomicLoad(&found);}
}
