# third_party

External code, kept unmodified except for the patches in `third_party/patches/`.

The Koshkina & Elder pipeline is a git submodule pinned at commit
`007d54e5530a66616ed5081ca35e0028b36aadb5`. Paths below are relative to the **repository root**
(the repo contains `jersey-rect/` as a subfolder); the submodule lives at
`jersey-rect/third_party/jersey-number-pipeline`:

```bash
# from the repository root
git submodule add https://github.com/mkoshkina/jersey-number-pipeline jersey-rect/third_party/jersey-number-pipeline
git submodule update --init jersey-rect/third_party/jersey-number-pipeline
```

Local changes to the submodule are stored as patch files in `third_party/patches/`, see
"Patch cho third_party" in `docs/setup_notes.md`. Record the pinned commit and install issues
in `docs/setup_notes.md`.
