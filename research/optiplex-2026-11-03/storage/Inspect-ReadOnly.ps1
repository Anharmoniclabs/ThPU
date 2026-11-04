# Read-only Windows inventory. Explicitly omits serial numbers, UniqueId and PNPDeviceID.
$ErrorActionPreference = 'Stop'
Get-Partition -DriveLetter C | Get-Disk |
    Select-Object Number,FriendlyName,FirmwareVersion,Size,IsBoot,IsSystem,PartitionStyle,BusType
Get-CimInstance Win32_DiskDrive |
    Select-Object Index,Model,FirmwareRevision,Size
Get-Disk | Select-Object Number,FriendlyName,FirmwareVersion,Size,IsBoot,IsSystem,PartitionStyle,BusType
Get-PhysicalDisk | Select-Object DeviceId,FriendlyName,PartNumber,Manufacturer,FirmwareVersion,Size
