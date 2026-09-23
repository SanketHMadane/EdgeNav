# Distance Estimation

EdgeNav uses monocular geometric distance estimation.

The pinhole-camera relationship is:

Z = fH / h

where:

- Z = estimated distance to the object
- f = camera focal length in pixels
- H = assumed physical object height
- h = detected bounding-box height in pixels

The prototype currently uses an assumed horizontal FOV of 70° to
derive focal length and approximate physical object dimensions:

- Cone: 0.30 m
- Stop sign: 0.75 m
- Person: 1.70 m

These values are deployment assumptions and are not treated as
ground-truth measurements.

A calibrated camera and measured object dimensions should be used
for deployment-level distance accuracy.
