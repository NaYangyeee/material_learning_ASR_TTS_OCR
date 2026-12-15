"""通过本机公开的 System.Speech API 合成。只读已安装中文音色，不播放声音。"""
import base64
from pathlib import Path
import os
import subprocess

# 文本只走标准输入。代码和参数保持固定，中文字符用 UTF-8 Base64 防止系统代码页误解。
SAY = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$buf = New-Object System.IO.MemoryStream
try {
    $voice = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
    if (-not $voice) { throw 'Requires a local zh-CN system voice' }
    $s.SelectVoice($voice.VoiceInfo.Name)
    $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::In.ReadLine()))
    $s.SetOutputToWaveStream($buf)
    $s.Speak($text)
    $s.SetOutputToNull()
    [Console]::Write([Convert]::ToBase64String($buf.ToArray()))
} finally {
    $s.Dispose()
    $buf.Dispose()
}
"""


def synthesize(text):
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    out = subprocess.run(
        [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", SAY],
        input=base64.b64encode(text.encode("utf-8")) + b"\r\n", capture_output=True,
        timeout=20, check=True, creationflags=subprocess.CREATE_NO_WINDOW
    )
    return base64.b64decode(out.stdout.strip(), validate=True)
