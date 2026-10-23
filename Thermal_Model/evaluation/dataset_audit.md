# Thermal dataset read-only audit

- CSV rows / distinct filenames: 808 / 808
- Decoded images: 808; missing: 0; corrupt: 0
- Encoded formats: {'JPEG': 808}; dimensions: {'320x240': 39, '640x480': 769}
- Decoded image modes: {'RGB': 808}
- Classes: {'LOW': 269, 'MEDIUM': 270, 'HIGH': 269}
- Exact duplicate groups: 32; near-duplicate dHash candidates (distance <= 2): 32
- Exact duplicate groups crossing train/validation: 10
- Seed-42 stratified split: 646 train / 162 validation; filename overlap: 0
- Capture groups shared by both splits: 36 of 127 groups
- Full-data thresholds: 28.39909°C / 29.68696°C
- Train-only thresholds: 28.39915°C / 29.68693°C
- Validation labels changed when rederived using training-only thresholds: 0/162
- Leaf-pixel count range: [2880, 2896]
- Deterministic three-per-class visual sample montage: `sample_visualization.png`
- Stored thermal-score box plot by generated class: `temperature_score_distribution.png`

dHash candidates require visual review; a small distance alone does not establish duplicate samples.
