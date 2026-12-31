"""Blender 5.2 offline pass. Nothing in this file changes a simulated pose."""
import bpy,sys,numpy as np,json,math,os,argparse,random
from pathlib import Path
from mathutils import Vector,Quaternion
from math import pi,sin,cos
ap=argparse.ArgumentParser()
ap.add_argument('--cpu',action='store_true')
ap.add_argument('--run',default='runs/cup2')
ap.add_argument('--out',default='frames')
ap.add_argument('--width',type=int,default=768)
ap.add_argument('--samples',type=int,default=5)
ap.add_argument('--cams',default='main,head,wrist')
ap.add_argument('--start',type=int,default=163)
ap.add_argument('--end',type=int)
ap.add_argument('--stride',type=int,default=4)
args=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
root=Path(args.run)
kind=json.loads((root/'results.json').read_text())['kind']
model=np.load('.cache/'+kind+'.npz')
names=list(model['names'])
with np.load(root/'trajectories.npz') as a:pos,quat=a['xpos'],a['xquat']
bpy.ops.wm.read_factory_settings(use_empty=True)
ctx=bpy.context
sc=ctx.scene
sc.render.engine='CYCLES'
dev=ctx.preferences.addons['cycles'].preferences
dev.compute_device_type='METAL';dev.refresh_devices()
for device in dev.devices:device.use=device.type=='METAL'
assert any(d.use for d in dev.devices)
sc.cycles.device='CPU' if args.cpu else 'GPU'
sc.cycles.samples=args.samples
sc.cycles.max_bounces=4
sc.cycles.diffuse_bounces=2
sc.cycles.glossy_bounces=2
sc.cycles.use_denoising=True
sc.cycles.denoiser='OPENIMAGEDENOISE'
sc.render.use_persistent_data=True
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.compression=10
sc.render.fps=60
sc.world=bpy.data.worlds.new('Daylight')
sc.world.use_nodes=True
tree=sc.world.node_tree
env=tree.nodes.new('ShaderNodeTexEnvironment')
env.image=bpy.data.images.load(str(Path(bpy.utils.resource_path('LOCAL'))/'datafiles/studiolights/world/interior.exr'))
bg=tree.nodes.get('Background')
tree.links.new(env.outputs[0],bg.inputs[0]);bg.inputs[1].default_value=.55
def mat(name,col,rough=.3,metal=0.,glow=0):
    a=bpy.data.materials.new(name);a.use_nodes=True
    b=a.node_tree.nodes.get('Principled BSDF')
    for key,v in [('Base Color',(*col,1)),('Roughness',rough),('Metallic',metal),('Emission Color',(*col,1)),('Emission Strength',glow)]:
        b.inputs[key].default_value=v
    return a
def textured(a,colors,scale,relief):
    t=a.node_tree;n=t.nodes;l=t.links
    uv=n.new('ShaderNodeTexCoord')
    mul=n.new('ShaderNodeVectorMath');mul.operation='MULTIPLY'
    mul.inputs[1].default_value=scale
    l.new(uv.outputs['Object'],mul.inputs[0])
    noise=n.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=3;noise.inputs['Detail'].default_value=5
    l.new(mul.outputs[0],noise.inputs[0])
    ramp=n.new('ShaderNodeValToRGB')
    for i,c in enumerate(colors):
        e=ramp.color_ramp.elements[i];e.color=(*c,1);e.position=[.25,.78][i]
    l.new(noise.outputs[0],ramp.inputs[0])
    bs=n.get('Principled BSDF')
    l.new(ramp.outputs[0],bs.inputs['Base Color'])
    bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=relief;bump.inputs['Strength'].default_value=.26
    l.new(noise.outputs[0],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
    return a
oak=textured(mat('Walnut',(.3,.1,.02),.34),[(.08,.024,.009),(.49,.23,.087)],(25,2,32),.00035)
stone=textured(mat('Honed basalt',(.2,.2,.2),.43),[(.024,.04,.047),(.155,.195,.21)],(22,22,22),.00025)
blue=mat('Petrol enamel',(.033,.145,.195),.29,.2)
silver=mat('Satin alloy',(.59,.62,.64),.29,.62)
poly=mat('Ivory composite',(.72,.72,.68),.29,.15)
steel=mat('Stainless',(.43,.44,.45),.25,.9)
visor=mat('Black glass',(.009,.013,.022),.13,.45)
black=mat('Graphite',(.022,.027,.031),.38,.35)
rubber=mat('Soft grip',(.034,.035,.035),.57)
clay=mat('Glaze',(.76,.56,.32),.23)
coffee=mat('Coffee beads',(.116,.036,.011),.21)
glow=mat('Task light',(1,.55,.21),.3,0,5)
brass=mat('Brass',(.58,.287,.09),.27,.83)
jade=mat('Celadon',(.05,.32,.28),.18)
white=mat('Porcelain',(.89,.80,.63),.19)
def obj(name,data):
    o=bpy.data.objects.new(name,data);sc.collection.objects.link(o);return o
def finish(o,p,m,bev=0,parent=None):
    o.location=p;o.data.materials.append(m)
    if parent:o.parent=parent
    if bev:
        b=o.modifiers.new('Rounded edges','BEVEL');b.width=bev;b.segments=3;b.harden_normals=True
    return o
def cube(p,size,m,bev=.002,parent=None):
    a,b,c=np.array(size)/2
    me=bpy.data.meshes.new('block')
    me.from_pydata([(x,y,z) for x in (-a,a) for y in (-b,b) for z in (-c,c)],[],[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)])
    o=obj('block',me)
    return finish(o,p,m,bev,parent)
def cyl(p,r,h,m,bev=.001,parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=h)
    o=ctx.object
    for f in o.data.polygons:f.use_smooth=len(f.vertices)==4
    return finish(o,p,m,bev,parent)
def mesh(name,v,f):
    me=bpy.data.meshes.new(name)
    me.vertices.add(len(v));me.vertices.foreach_set('co',np.asarray(v,np.float32).ravel())
    me.loops.add(3*len(f));me.loops.foreach_set('vertex_index',np.asarray(f,np.int32).ravel())
    me.polygons.add(len(f));me.polygons.foreach_set('loop_start',np.arange(len(f),dtype=np.int32)*3)
    me.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    me.update()
    return obj(name,me)
parts=[obj(n,None) for n in names]
for part in parts:part.rotation_mode='QUATERNION'
for name,(i,p,q,mi) in json.loads(str(model['meta'])).items():
    o=mesh(name,model[name+'_v'],model[name+'_f'])
    m=black if mi==1 else (silver if 'roll' in name or 'yaw' in name or 'elbow' in name else poly)
    if name=='head_link':m=visor
    if 'hand' in name:m=black if 'palm' in name or '_0_' in name else rubber
    finish(o,p,m,parent=parts[i]);o.rotation_mode='QUATERNION';o.rotation_quaternion=q
    if name.endswith('_link') and 'hand' in name:
        weld=o.modifiers.new('STL seam','WELD');weld.merge_threshold=.000005
def by(n):return parts[names.index(n)]
for n,m in [('source',oak),('dest',blue)]:
    cube((0,0,-.018),(.30,.198,.036),m,.004,by(n))
    cube((0,0,-.040),(.27,.183,.010),steel,.002,by(n))
    cube((0,0,-.055),(.16,.12,.02),black,.004,by(n))
# Dark visor insert behind the open shell in the source CAD.
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32,radius=1.)
mask=ctx.object
mask.scale=(.056,.049,.065)
for face in mask.data.polygons:face.use_smooth=True
finish(mask,(.006,0,.398),visor,parent=by('torso_link_rev_1_0'))
item=by('item')
if kind=='coffee':
    # Revolved cross-section, with an open top and 4 mm rim.
    profile=[(.0001,0),(.0315,0),(.0335,.001),(.034,.0035),(.034,.081),(.0335,.0825),(.032,.083),(.0305,.0825),(.030,.081),(.030,.008),(.028,.006),(.0001,.006)]
    v=[];f=[];N=96
    for j,(r,z) in enumerate(profile):
        for i in range(N):
            v.append((r*cos(i*2*pi/N),r*sin(i*2*pi/N),z))
            if j:
                a=(j-1)*N+i;b=(j-1)*N+(i+1)%N;f.extend([(a,b,b+N),(a,b+N,a+N)])
    finish(mesh('Café cup',v,f),(0,0,0),white,parent=item)
    cyl((0,0,.018),.03405,.002,brass,.0002,item)
    for n in names:
        if n.startswith('drop'):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=.009)
            o=ctx.object
            for face in o.data.polygons:face.use_smooth=True
            finish(o,(0,0,0),coffee,parent=by(n))
else:
    for z,r,h,a in [(.062,.029,.124,jade),(.138,.017,.028,jade),(.159,.019,.014,brass),(.055,.0292,.04,white)]:cyl((0,0,z),r,h,a,.001,item)
# Cabinetry, espresso machine and glossy tile wall, behind the working envelope.
cube((.40,0,.70),(.44,3,.07),stone,.006)
cube((.40,0,.34),(.39,3,.66),oak)
for i in range(-24,25):cube((.606,i*.06,.33),(.018,.042,.65),oak,.004)
cube((0,0,-.03),(5,6,.06),stone)
cube((-.94,0,1.05),(.1,4,2.5),stone)
cube((-.69,0,.39),(.40,3.7,.78),oak)
cube((-.68,0,.79),(.47,3.7,.04),stone)
random.seed(47)
tiles=[mat('Tile',(.072+i*.012,.159+i*.015,.143+i*.016),.22) for i in range(4)]
for i in range(-11,12):
    for j in range(8):
        cube((-.881,i*.166+(j%2)*.083,.862+j*.103),(.013,.163,.100),random.choice(tiles),.002)
for z in (1.27,1.61):
    cube((-.77,0,z),(.235,3.5,.035),oak)
    cube((-.68,0,z-.02),(.018,3.46,.005),glow)
    for j in range(-9,10):
        y=j*.16
        h=random.uniform(.087,.188)
        cyl((-.762,y,z+.018+h/2),.05,h,random.choice([black,white,clay,jade]),.004)
        cyl((-.762,y,z+.025+h),.051,.014,brass if j%2 else oak)
for y in (-.39,.65):
    cube((-.681,y,.971),(.27,.445,.32),steel,.02)
    cube((-.533,y,1.065),(.064,.449,.14),black,.01)
    cube((-.54,y,.833),(.186,.428,.035),steel,.01)
    for dy in (-.10,.1):
        cyl((-.51,y+dy,.976),.044,.04,steel)
        cyl((-.51,y+dy,.89),.032,.076,white,.004)
        cyl((-.51,y+dy,.93),.029,.001,coffee,0)
        for a in (-1,1):
            o=cyl((-.498,y+dy+a*.029,1.065),.014,.015,brass)
            o.rotation_euler.y=pi/2
for y in (-.79,.55,.73,.91):
    cyl((.41,y,.85),.055,.23,black if y<0 else white,.004)
    cyl((.41,y,.97),.056,.022,oak,.004)
def aim(o,p,target):
    o.location=p;o.rotation_euler=(Vector(target)-Vector(p)).to_track_quat('-Z','Y').to_euler()
for p,energy,size,tint in [((.85,-1,2.3),72,1.,(1.,.86,.7)),((-.4,.75,1.94),54,.74,(1.,.67,.39)),((.85,1.,1.6),30,1.2,(.74,.88,1.))]:
    light=bpy.data.lights.new('Softbox','AREA')
    light.energy=energy;light.shape='DISK';light.size=size;light.color=tint
    aim(obj('Softbox',light),p,(.25,-.1,.92))
# Window and sill across the counter
cube((1.74,0,.445),(.14,5,.89),stone)
cube((1.74,0,.90),(.22,5,.032),oak)
for y in range(-4,5):cube((1.74,y*.49,1.64),(.069,.024,1.48),black)
cube((1.74,0,1.28),(.05,5,.022),black)
cams={}
for n,loc,target,lens,parent in [
    ('main',(1.24,.43,1.29),(.19,-.118,1.026),35,None),
    ('head',(.103,0,.422),(.36,-.18,.16),17,by('torso_link_rev_1_0')),
    ('wrist',(-.05,.041,.094),(.118,.059,-.003),15,by('right_wrist_yaw_link'))]:
    cam=bpy.data.cameras.new(n);cam.lens=lens;cam.clip_start=.005;cam.clip_end=15
    o=obj(n,cam);cams[n]=o;o.parent=parent
    aim(o,loc,target)
    if n=='main':
        cam.dof.use_dof=True;cam.dof.focus_distance=1.10;cam.dof.aperture_fstop=5.6
def update(i):
    for j,o in enumerate(parts):
        o.location=pos[i,j];o.rotation_quaternion=quat[i,j]
for n in args.cams.split(','):
    sc.camera=cams[n]
    sc.render.resolution_x=args.width;sc.render.resolution_y=round(args.width*9/16)
    out=Path(args.out)/n;out.mkdir(exist_ok=True,parents=True)
    for i in range(args.start,(args.end or args.start)+1,args.stride):
        path=out/f'{i:04d}.png'
        if path.exists():continue
        update(i)
        sc.render.filepath=str(path.resolve())
        print(path,sc.cycles.device,flush=True)
        bpy.ops.render.render(write_still=True)
