"""Camera-space projection shared by physical contact passes and Blender."""

EXTERNAL = {
    "server_rack": ((0.195, -0.535, 1.185), (0.466, -0.202, 0.994), 35),
    "cafe": ((1.24, 0.43, 1.29), (0.19, -0.118, 1.026), 35),
    "warehouse": ((-0.56, -2.62, 1.25), (0.17, 0, 0.745), 30),
}

# Side-by-side independent recordings in one metric coordinate frame.
EXTERNAL["cross_lineup"] = ((6.05, 0.36, 1.12), (0, 0, 0.875), 49)
EXTERNAL["cross_compare"] = ((5.95, -0.55, 1.37), (0, 0, 0.906), 46)
