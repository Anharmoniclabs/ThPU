# SSD controller investigation — read-only

No production utility was run, no vendor-specific device commands were issued,
and neither drive was formatted, erased or flashed. Serial numbers remain local
and are absent from this publication.

## Machine identity observed

| Windows disk | Model | Firmware | Boot / system | Finding |
|---|---|---|---|---|
| 0 | Axiom C560 Series SSD | P0614D | false / false | MBR; about 465.8 GiB; D: and E: observed |
| 1 | THNSN5256GPUK NVMe TOSHIBA 256GB | 5KDA4103 from Win32_DiskDrive | true / true | GPT; `Get-Partition -DriveLetter C \| Get-Disk` identifies this disk as backing C: |

Windows presents the disks through Intel RST/RAID. A G: logical volume appeared
in some observations but its physical association was not verified; it is not
asserted to belong to Disk 0. Disk numbers are observations, not persistent
identities for any future destructive action.

For the Axiom, `Get-PhysicalDisk.PartNumber` and manufacturer were blank. The
existing hardware inventory contained the model, disk number, media, reported
bus, capacity and partition information, but no exact Axiom part number or
hardware revision. No external label was available for inspection. The matching
firmware string does not independently identify the controller silicon or board.

## Documents inspected

The archive was downloaded and decompressed in memory. Only document contents
were parsed; executable members were not launched. Archive/file CRC checks
passed. The source is a third-party mirror of vendor-named documents, not an
authenticated Axiom release or authorization to use a production tool.

[Package inspected](https://dl.barryblueice.cn/download/MPTOOLS/SMI/2246EN/SM2246AB_MPP0628B_FWP0614D_NewDB-160905.7z)

| Item | Bytes | SHA-256 |
|---|---:|---|
| SM2246AB_MPP0628B_FWP0614D_NewDB-160905.7z | 1245815 | `3a5eb5232ede2c9462703c9783dd2d70ecfdcff47ab72eccb1aa041d2cb09cea` |
| SM2246ENAA_AB FW Release Note- P0614D_20160805.pdf | 345954 | `f2c6de7b9e9f1b99258e32bafeed6e4a997a0e91ac0b729dd2928fae7842ea78` |
| SM2246_FW_Compatibility.xlsx | 11596 | `a484bec0bab98c8d3ec30c2185a7fb0015620f0fa2c5d838e61cf8d6e376316e` |

Both documents are inside the archive's `SM2246AB_MPP0628B_FWP0614D_NewDB-160905/`
directory. This was the standard NewDB package; a separate RDT-capable listing
was encountered but not substituted for these inspected bytes. Proprietary
firmware executables and the vendor documents are not redistributed here.

### Finding 1: identification of this Axiom board

**Not established by either document.**

- Release notes, page 2: the P0614D row associates MP Tool P0628B with ISP P0614D and describes firmware changes.
- Release notes, page 5: the O0617A history entry distinguishes AA/AB controller security behavior. It does not identify which variant is fitted to this Axiom SSD.
- No Axiom, C560 or board identification appears in the ten-page release note.
- Compatibility workbook, `Sheet1!A1:E5`: only old/new firmware-version labels and V/X markers. Row 5 has A5=P0614D, B5:D5=X and E5=V. It lists no Axiom part number, PCB identifier or hardware revision. Sheets 2 and 3 are empty; no hidden rows, comments or drawings add identification.

### Finding 2: arbitrary user-program RAM execution

**No verified load → execute → read-result interface is documented.**

- Release notes, page 3, P0115G item 6: an internal code-loading fix during recovery from device sleep.
- Page 6, N1114H item 2: a microcode-download timeout fix.
- Page 9: references to DMA buffer commands and microcode downloads, without an arbitrary user-program ABI.
- Across pages 1–10 there is no user-code RAM address map, upload protocol, entry point/start command, required image format or result-return procedure.
- Workbook `Sheet1`, rows 1–5, contains no command or API definition.

This is a documentation gap, not proof that controller modification is
physically impossible. Formatting cannot supply the missing execution interface.
No SSD port plan or firmware write was attempted.

## Toshiba and recovery boundary

The initial Toshiba XG4 investigation did not establish a supported controller
SDK, development mode or user-code execution command. The later detailed
document review concerned the Axiom/SM2246EN hypothesis, not Toshiba firmware.

No board-specific recovery procedure or restorable Windows disk backup was
verified in this session. Before any future destructive proposal, it would need
both a proven execution/recovery interface and an independently verified backup.
Restoring a full boot-disk image to a separate compatible drive and boot-testing
it would be materially stronger evidence than merely listing backup files.
Those actions were not performed. The SSDs remain outside the execution path.
