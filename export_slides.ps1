# Export the final deck with PowerPoint itself:
#   * IPI_Detection_Final_Slides.pdf  (the file to submit on WebCampus)
#   * optional PNG of every slide (for checking), with -Png <folder>
#
# Run from the project root:
#   powershell -ExecutionPolicy Bypass -File .\export_slides.ps1
#   powershell -ExecutionPolicy Bypass -File .\export_slides.ps1 -Png C:\path\to\folder
param([string]$Png = "")

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pptx = Join-Path $root "IPI_Detection_Final_Slides.pptx"
$pdf  = Join-Path $root "IPI_Detection_Final_Slides.pdf"

$app = New-Object -ComObject PowerPoint.Application
try {
    # Open(FileName, ReadOnly, Untitled, WithWindow)
    $deck = $app.Presentations.Open($pptx, -1, 0, 0)
    $deck.SaveAs($pdf, 32)                      # 32 = ppSaveAsPDF
    Write-Output "saved $pdf"
    if ($Png) {
        New-Item -ItemType Directory -Force $Png | Out-Null
        foreach ($s in $deck.Slides) {
            $s.Export((Join-Path $Png ("slide{0:D2}.png" -f $s.SlideIndex)), "PNG", 1600, 900)
        }
        Write-Output "saved $($deck.Slides.Count) slide images to $Png"
    }
    $deck.Close()
} finally {
    $app.Quit()
}
