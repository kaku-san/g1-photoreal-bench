"""CC0 box projection with metric scale. Independent microstructure on the G1."""

from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1] / "assets/pbr"


def mat(name, col, rough=0.3, metal=0, glow=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    s = m.node_tree.nodes["Principled BSDF"]
    for k, v in [
        ("Base Color", (*col, 1)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Emission Color", (*col, 1)),
        ("Emission Strength", glow),
    ]:
        s.inputs[k].default_value = v
    if metal > 0.4:
        s.inputs["Anisotropic"].default_value = 0.42
    return m


def brushed(m, level=0.02):
    t = m.node_tree
    n = t.nodes
    l = t.links.new
    p = n["Principled BSDF"]
    rough = p.inputs["Roughness"].default_value
    co = n.new("ShaderNodeTexCoord")
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 290
    noise.inputs["Detail"].default_value = 3
    l(co.outputs["Object"], noise.inputs["Vector"])
    v = n.new("ShaderNodeMapRange")
    v.inputs[3].default_value = rough * 0.72
    v.inputs[4].default_value = rough * 1.26
    l(noise.outputs[0], v.inputs[0])
    l(v.outputs[0], p.inputs["Roughness"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00007
    bump.inputs["Strength"].default_value = level
    l(noise.outputs[0], bump.inputs["Height"])
    l(bump.outputs[0], p.inputs["Normal"])
    return m


def scan(key, scale, metal=0, tint=None):
    m = mat(key, (0.45, 0.4, 0.32), 0.38, metal)
    t = m.node_tree
    n = t.nodes
    l = t.links.new
    p = n["Principled BSDF"]
    co = n.new("ShaderNodeTexCoord")
    v = n.new("ShaderNodeVectorMath")
    v.operation = "SCALE"
    v.inputs["Scale"].default_value = scale
    l(co.outputs["Object"], v.inputs[0])

    def tex(chan):
        path = ROOT / (key + "_" + chan + ".jpg")
        im = n.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(str(path), check_existing=True)
        if chan != "Diffuse":
            im.image.colorspace_settings.name = "Non-Color"
        im.projection = "BOX"
        im.projection_blend = 0.14
        l(v.outputs[0], im.inputs["Vector"])
        return im.outputs[0]

    base = tex("Diffuse")
    ao = n.new("ShaderNodeMixRGB")
    ao.blend_type = "MULTIPLY"
    ao.inputs[0].default_value = 0.42
    l(base, ao.inputs[1])
    l(tex("AO"), ao.inputs[2])
    if tint is not None:
        col = n.new("ShaderNodeMixRGB")
        col.inputs[0].default_value = 0.79
        l(ao.outputs[0], col.inputs[1])
        col.inputs[2].default_value = (*tint, 1)
        l(col.outputs[0], p.inputs["Base Color"])
    else:
        l(ao.outputs[0], p.inputs["Base Color"])
    l(tex("Rough"), p.inputs["Roughness"])
    normal = n.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 0.32
    l(tex("nor_gl"), normal.inputs["Color"])
    l(normal.outputs[0], p.inputs["Normal"])
    return m
