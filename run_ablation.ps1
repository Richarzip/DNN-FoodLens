$ErrorActionPreference = "Stop"
$runs = @(
    @{ u = "none"; tag = "F0_frozen" },
    @{ u = "l4";   tag = "F1_layer4" },
    @{ u = "l34";  tag = "F2_l34" },
    @{ u = "all";  tag = "F3_all" }
)
foreach ($r in $runs) {
    Write-Host "===== $($r.tag) =====" -ForegroundColor Cyan
    python train.py --unfreeze $r.u --epochs 15 --tag $($r.tag) *>&1 |
        Tee-Object -FilePath "log_$($r.tag).txt"
}