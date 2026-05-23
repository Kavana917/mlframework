from __future__ import annotations

import opensim as osim

from mlframework.config_loader import load_yaml


def scale_model_mass(model: osim.Model, weight_kg: float, height_cm: float) -> osim.Model:
    """Scale body masses from reference anthropometry (weight + slight height factor)."""
    ref = load_yaml("profiles.yaml")["reference"]
    mass_scale = max(0.5, min(1.8, weight_kg / ref["weight_kg"]))
    height_scale = max(0.85, min(1.15, height_cm / ref["height_cm"]))
    combined = mass_scale * (0.7 + 0.3 * height_scale)

    for i in range(model.getBodySet().getSize()):
        body = model.getBodySet().get(i)
        body.setMass(body.getMass() * combined)
        inertia = body.getInertia()
        m = inertia.getMoments()
        p = inertia.getProducts()
        body.setInertia(
            osim.Inertia(
                m[0] * combined,
                m[1] * combined,
                m[2] * combined,
                p[0] * combined,
                p[1] * combined,
                p[2] * combined,
            )
        )
    model.initSystem()
    return model
