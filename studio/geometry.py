"""Mesh constructors shared with the original studio."""

import bpy, numpy as np

sc = bpy.context.scene
ctx = bpy.context


def obj(name, data):
    o = bpy.data.objects.new(name, data)
    sc.collection.objects.link(o)
    return o


def finish(o, p, m, bev=0, parent=None):
    o.location = p
    o.data.materials.append(m)
    if parent:
        o.parent = parent
    if bev:
        b = o.modifiers.new("Rounded edges", "BEVEL")
        b.width = bev
        b.segments = 3
        b.harden_normals = True
    return o


def cube(p, size, m, bev=0.002, parent=None):
    a, b, c = np.array(size) / 2
    me = bpy.data.meshes.new("block")
    me.from_pydata(
        [(x, y, z) for x in (-a, a) for y in (-b, b) for z in (-c, c)],
        [],
        [
            (0, 1, 3, 2),
            (4, 6, 7, 5),
            (0, 4, 5, 1),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 5, 7, 3),
        ],
    )
    o = obj("block", me)
    return finish(o, p, m, bev, parent)


def cyl(p, r, h, m, bev=0.001, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=h)
    o = ctx.object
    for f in o.data.polygons:
        f.use_smooth = len(f.vertices) == 4
    return finish(o, p, m, bev, parent)


def mesh(name, v, f):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.loops.add(3 * len(f))
    me.loops.foreach_set("vertex_index", np.asarray(f, np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(len(f), dtype=np.int32) * 3)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.update()
    return obj(name, me)
