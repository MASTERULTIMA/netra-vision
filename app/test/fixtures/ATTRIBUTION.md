# Test fixture provenance and attribution

These files are used only by the automated tests (detector parity, preprocessing, EXIF handling). They are not shipped in the app (`assets/` does not include `test/`). They were created on 2026-10-26 by `tool/model_parity/generate_parity_fixtures.py`.

## Photographs (third-party, used under their licences)

Changes for all of them: the image was downscaled (longest side 500, 640 or 800 px), re-encoded as JPEG quality 90 without metadata, and used to compute reference model outputs.

| File | Title | Author | Source | Licence |
| :-- | :-- | :-- | :-- | :-- |
| `images/oi_10d72fcb951b4afb.jpg` | Ickworth Park (NT) 16-03-2014 | Karen Roe | https://www.flickr.com/photos/karen_roe/19243024625 (via Open Images V7) | CC BY 2.0 |
| `images/oi_1a4bd8e3c04cedce.jpg` | Crystal Cruises Crystal Serenity Cruise Penthouse 10091 | Gary Bembridge | https://www.flickr.com/photos/tipsfortravellers/15245488322 (via Open Images V7) | CC BY 2.0 |
| `images/oi_0588003ad9bf9122.jpg` | Bedrolls in tatami room | Ruth Hartnup | https://www.flickr.com/photos/ruthanddave/407496624 (via Open Images V7) | CC BY 2.0 |
| `images/ugm_test_0081_f12.jpg` | Frame 12 of test video 0081 | Muhammad Ihsan, Agus Harjoko, Muhammad Alfian Amrizal (Universitas Gadjah Mada) | Pothole Videos v3, Mendeley Data, doi:10.17632/5bwfg4v4cd.3 | CC BY 4.0 |

Open Images lists the photo licences per image and does not warrant them. No endorsement by any author or by the dataset creators is implied. The three indoor photos were selected from images already screened for people (see `googlecolab/NETRA_VISION_Indoor_OpenImages_v1/README.md`, rule E10). One contains painted portraits, not real people.

## Synthetic images (created for the tests, no third-party content)

- `images/exif_orientation_6.jpg`: 64 x 32 grey image, red block at the stored top-left, blue block at the stored bottom-right, EXIF Orientation = 6.
- `images/no_exif.jpg`: the same pixels without EXIF.

## Reference outputs

`model_parity/*.json` hold Ultralytics 8.4.182 reference outputs computed from:

- `yolo11n.pt` (official COCO weights, SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, AGPL-3.0);
- `googlecolab/NETRA_VISION_Pothole_UGM_v1/runs/yolo11n_pothole_v1_s0/weights/best.pt` (SHA-256 `1286a21e00f564c1510411354cdc698b0d9013057f75c11bd014015b5d990f79`).

They contain numbers only, no image content.
