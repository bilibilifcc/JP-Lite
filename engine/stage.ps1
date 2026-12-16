$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
$install = if ($env:VOICE_HOME) { $env:VOICE_HOME } else {'..\..\LyricsScreen\lyrics-p4\dist\ex-pet-native-win-x64'}
if (!(Test-Path -LiteralPath '../runtime')) {New-Item -ItemType Directory -Path ../runtime | Out-Null}
foreach ($name in @('frontend.exe','Qt5Core_conda.dll','zlib.dll','zstd.dll','icudt73.dll','icuuc73.dll','icuin73.dll','msvcp140.dll','msvcp140_1.dll','msvcp140_2.dll','vcomp140.dll','vcruntime140.dll','vcruntime140_1.dll')) {
    Copy-Item -LiteralPath (Join-Path "$install\bin" $name) -Destination ../runtime
}
foreach ($name in 'dict','licenses') {
    $source = if ($name -eq 'dict') {"$install\voice\dict"} else {"$install\licenses"}
    if (!(Test-Path -LiteralPath "../runtime\$name")) { Copy-Item -LiteralPath $source -Destination ../runtime -Recurse }
}
Copy-Item -LiteralPath ../cache/build/engine/Release/voice.exe,../cache/build/engine/Release/speak.exe -Destination ../runtime
} finally { Pop-Location }
