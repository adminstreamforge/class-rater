# Builds a synthetic ~2-minute "chess class" (Windows TTS, two voices, chessboard video).
# Contains no real recording: safe to upload to the live Space for end-to-end tests.
# Run with Windows PowerShell 5.1 (System.Speech is not available in PowerShell 7):
#   powershell -ExecutionPolicy Bypass -File scripts/make_mock_class.ps1
param([string]$Out = "mock/mock_class.mp4", [int]$Repeat = 1)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$tmp = Join-Path $env:TEMP ("mockclass_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$lines = @(
  @("T", "Hello everyone, good evening! How are you all today?"),
  @("S", "Hello ma'am, I am fine."),
  @("T", "Very good. Riya, how was your day at school?"),
  @("S", "It was good ma'am, I played chess with my brother."),
  @("T", "Excellent! We have a new friend today. Arjun, can you introduce yourself?"),
  @("S", "My name is Arjun and I am in class four."),
  @("T", "Welcome Arjun! Today we will learn how the knight moves on the board."),
  @("T", "The knight moves in an L shape. Two squares forward and one square to the side."),
  @("T", "Arjun, where can the knight on g1 move?"),
  @("S", "It can go to f3 ma'am."),
  @("T", "Well done Arjun! Riya, can the knight jump over the pawn?"),
  @("S", "Yes ma'am, the knight can jump."),
  @("T", "Perfect, great answer. Now let us solve a puzzle. White to move and win the queen."),
  @("S", "Knight to d5, fork!"),
  @("T", "Brilliant, that is a fork on the king and queen."),
  @("T", "So today we learned how the knight moves and what a fork is."),
  @("T", "For homework, please solve the five knight puzzles on lichess before the next class."),
  @("S", "Okay ma'am, thank you."),
  @("T", "Thank you everyone. Bye bye, see you in the next class. Take care!")
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$names = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name })
# Pick one female and one male voice so the two speakers sound clearly different.
$voices = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo })
$teacher = ($voices | Where-Object { $_.Gender -eq "Female" } | Select-Object -First 1).Name; if (-not $teacher) { $teacher = $names[0] }
$student = ($voices | Where-Object { $_.Gender -eq "Male" } | Select-Object -First 1).Name; if (-not $student) { $student = $names[-1] }
Write-Output "Teacher voice: $teacher / student voice: $student"
$gap = Join-Path $tmp "gap.wav"
ffmpeg -v error -y -f lavfi -i "anullsrc=r=22050:cl=mono" -t 0.6 -c:a pcm_s16le $gap
$list = New-Object System.Collections.Generic.List[string]
$i = 0
for ($r = 0; $r -lt $Repeat; $r++) {
  foreach ($l in $lines) {
    if ($l[0] -eq "T") { $synth.SelectVoice($teacher) } else { $synth.SelectVoice($student) }
    $f = Join-Path $tmp ("{0:D4}.wav" -f $i); $i++
    $synth.SetOutputToWaveFile($f); $synth.Speak($l[1])
    $list.Add("file '$($f -replace '\\','/')'")
    $list.Add("file '$($gap -replace '\\','/')'")
  }
}
$synth.SetOutputToNull(); $synth.Dispose()
Set-Content -Path (Join-Path $tmp "list.txt") -Value $list -Encoding ascii
ffmpeg -v error -y -f concat -safe 0 -i (Join-Path $tmp "list.txt") -ar 16000 -ac 1 (Join-Path $tmp "speech.wav")
$outDir = Split-Path $Out
if ($outDir) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }
ffmpeg -v error -y -f lavfi -i "color=s=1280x720:r=5,geq=lum='if(mod(floor(X/90)+floor(Y/90),2),200,90)':cb=128:cr=128" -i (Join-Path $tmp "speech.wav") -shortest -c:v libx264 -tune stillimage -pix_fmt yuv420p -g 25 -c:a aac -b:a 64k $Out
Remove-Item -Recurse -Force $tmp
Write-Output "Wrote $Out"
