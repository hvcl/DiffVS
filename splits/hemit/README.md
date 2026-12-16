# HEMIT splits

All files list HEMIT 1024x1024 tile filenames, one per line. They contain
identifiers only, not HEMIT image data.

| File | Tiles | Use |
| --- | --- | --- |
| `hemit_train_ids.txt` | 3,717 | training (all tiles of the HEMIT `train` folder) |
| `hemit_val_ids.txt` | 630 | validation (all tiles of the HEMIT `val` folder) |
| `hemit_test_all_ids.txt` | 941 | test tiles the paper split was selected from |
| `hemit_test_no_overlap_no_empty_ids.txt` | 292 | **paper test set** |
| `hemit_test_empty_excluded_ids.txt` | 6 | empty tiles removed from the paper test set |

The original 1024x1024 tiles were extracted from WSIs at a 512-pixel stride.
To remove overlap, we retained tiles whose `_patch_<row>_<column>` indices are
both even. The six IDs in `hemit_test_empty_excluded_ids.txt` were subsequently
excluded as empty tiles.

The paper split was selected from `hemit_test_all_ids.txt`, which has 941 of
the 945 tiles in the HEMIT `test` folder. The four tiles not in this list are
`[8047,49901]_patch_4_0.tif`, `[8047,49901]_patch_5_0.tif`,
`[8047,49901]_patch_6_0.tif` and `[8187,46863]_patch_0_1.tif`. Applying the
selection to the full 945-tile folder would add two tiles (`_patch_4_0` and
`_patch_6_0` of `[8047,49901]`) and give 294 IDs. To regenerate the released
292 IDs, run:

```bash
python scripts/generate_hemit_test_split.py \
  --output /path/to/hemit_test_no_overlap_no_empty_ids.txt
```

The HEMIT dataset itself is governed by its original access and redistribution
terms; users must obtain it through the dataset provider.