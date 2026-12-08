# Convert a .docx to .pdf with Microsoft Word (COM) and print the page count.
param([Parameter(Mandatory=$true)][string]$DocxPath)
$docx = (Resolve-Path $DocxPath).Path
$pdf = [System.IO.Path]::ChangeExtension($docx, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($docx, $false, $true)
  $doc.ExportAsFixedFormat($pdf, 17)   # 17 = wdExportFormatPDF
  $pages = $doc.ComputeStatistics(2)   # 2 = wdStatisticPages
  $words = $doc.ComputeStatistics(0)   # 0 = wdStatisticWords
  Write-Output ("{0}: {1} pages, {2} words -> {3}" -f [System.IO.Path]::GetFileName($docx), $pages, $words, $pdf)
  $doc.Close(0)
} finally {
  $word.Quit()
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
