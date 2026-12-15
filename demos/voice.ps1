param([string]$Text = "请帮我查一下物流。", [string]$OutFile = "sample-voice.wav")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $cn = $voice.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq "zh-CN" } | Select-Object -First 1
    if (-not $cn) { throw "请先安装 Windows 中文普通话桌面语音，或者使用包内的 sample.wav。" }
    $voice.SelectVoice($cn.VoiceInfo.Name)
    $target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutFile)
    if (Test-Path -LiteralPath $target) { throw "目标文件已存在，请用 -OutFile 指定新文件。" }
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $voice.SetOutputToWaveFile($target, $format)
    $voice.Speak($Text)
    Write-Output "$($cn.VoiceInfo.Name) $target"
} finally { $voice.Dispose() }
