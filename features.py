"""Plain-language descriptions of the 16 bean measurements.

All measurements come from a photo of a single bean, so lengths are in pixels and
areas in pixels². Formulas were checked against the values in the dataset.
Symbols: A = area, P = perimeter, L = major axis length, l = minor axis length.
"""

FEATURES = {
    "Area": {
        "group": "Size",
        "short": "How big the bean looks in the photo.",
        "detail": "The number of pixels inside the bean's outline (A).",
    },
    "Perimeter": {
        "group": "Size",
        "short": "The length of the bean's outline.",
        "detail": "The distance all the way around the bean's edge (P). Bumpy or long beans have a "
                  "bigger perimeter for their size.",
    },
    "MajorAxisLength": {
        "group": "Size",
        "short": "How long the bean is.",
        "detail": "The length of the longest line that fits across the bean (L).",
    },
    "MinorAxisLength": {
        "group": "Size",
        "short": "How wide the bean is.",
        "detail": "The longest line across the bean at right angles to its length (l).",
    },
    "ConvexArea": {
        "group": "Size",
        "short": "The area if the outline were stretched tight like a rubber band.",
        "detail": "Pixels inside the smallest convex shape that contains the bean. It fills in any "
                  "dents, so it is always at least as big as Area.",
    },
    "EquivDiameter": {
        "group": "Size",
        "short": "The diameter of a circle with the same area as the bean.",
        "detail": "√(4A/π). A single number for overall size that ignores shape.",
    },
    "AspectRation": {
        "group": "Shape",
        "short": "Length divided by width. 1 = as wide as long; bigger = longer and thinner.",
        "detail": "L / l. (The column name is misspelled in the original dataset.)",
    },
    "Eccentricity": {
        "group": "Shape",
        "short": "How stretched the bean is, from 0 (a circle) to nearly 1 (a long oval).",
        "detail": "The eccentricity of the ellipse with the same spread as the bean. "
                  "It tells a similar story to AspectRation.",
    },
    "Extent": {
        "group": "Shape",
        "short": "How much of its bounding rectangle the bean fills.",
        "detail": "Area ÷ the area of the smallest upright rectangle around the bean. "
                  "Lower values mean a more irregular or tilted shape.",
    },
    "Solidity": {
        "group": "Shape",
        "short": "How free of dents the outline is. 1 = no dents at all.",
        "detail": "Area / ConvexArea. Also called convexity. Almost every bean is above 0.97, "
                  "so small differences matter.",
    },
    "roundness": {
        "group": "Shape",
        "short": "How close the outline is to a circle. 1 = a perfect circle.",
        "detail": "4πA / P². Smooth, round beans score high; long or bumpy ones lower.",
    },
    "Compactness": {
        "group": "Shape",
        "short": "How round the bean is, judged by its length. 1 = a circle.",
        "detail": "EquivDiameter / L: the width of a same-area circle divided by the bean's length.",
    },
    "ShapeFactor1": {
        "group": "Shape factor",
        "short": "Length relative to area. Higher for small, elongated beans.",
        "detail": "L / A.",
    },
    "ShapeFactor2": {
        "group": "Shape factor",
        "short": "Area relative to length cubed. Higher for small, round beans.",
        "detail": "A / L³.",
    },
    "ShapeFactor3": {
        "group": "Shape factor",
        "short": "Area compared with a circle as wide as the bean is long. 1 = a circle.",
        "detail": "4A / (πL²), which equals Compactness².",
    },
    "ShapeFactor4": {
        "group": "Shape factor",
        "short": "How closely the bean matches a perfect ellipse of its length and width. 1 = exact.",
        "detail": "A / (π · L/2 · l/2). Almost every bean is above 0.98.",
    },
}


def tooltip(name):
    f = FEATURES[name]
    return f"{f['short']}\n\n{f['detail']}"
