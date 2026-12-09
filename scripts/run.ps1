param(
    [Parameter(Mandatory=$true)][ValidateSet('pilot','budget-sweep','controlled')][string]$Stage,
    [string]$Python = 'python',
    [string]$Root = 'results/reproduction',
    [string]$Pilot
)
$ErrorActionPreference = 'Stop'
if (-not $Pilot) { $Pilot = Join-Path $Root 'pilot' }
$Run = Join-Path $Root $Stage
$ModelArgs = @('--model','Qwen/Qwen2.5-0.5B','--revision','060db6499f32faf8b98477b0a26969ef7d8b9987',
               '--dataset-revision','740312add88f781978c0658806c59bc2815b9866')
function Invoke-Run {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}
switch ($Stage) {
    'pilot' {
        $Eval = @('--split','test','--limit','96','--batch-size','12','--budget','256')
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --output "$Run/base.jsonl"
        Invoke-Run -m math_posttraining.train sft @ModelArgs --steps 64 --output "$Run/sft"
        Invoke-Run -m math_posttraining.train grpo @ModelArgs --steps 20 --sft-adapter "$Run/sft" --output "$Run/grpo"
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --adapter "$Run/sft" --output "$Run/sft.jsonl"
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --adapter "$Run/grpo" --output "$Run/grpo.jsonl"
        Invoke-Run -m math_posttraining.analyze --input $Run --output "$Run/analysis"
    }
    'budget-sweep' {
        Invoke-Run -m math_posttraining.budget_sweep --pilot $Pilot --output "$Run/analysis"
    }
    'controlled' {
        $StartingAdapter = Join-Path $Pilot 'sft'
        $Train = @('--sft-adapter',$StartingAdapter,'--steps','400','--max-seconds','150','--learning-rate','0.00001')
        Invoke-Run -m math_posttraining.train sft @ModelArgs @Train --output "$Run/sft-continued"
        Invoke-Run -m math_posttraining.train grpo @ModelArgs @Train --output "$Run/grpo"
        $Eval = @('--split','test','--limit','24','--offset','112','--budget','256','--batch-size','24','--cache','static')
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --adapter $StartingAdapter --output "$Run/start.jsonl"
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --adapter "$Run/sft-continued" --output "$Run/sft-continued.jsonl"
        Invoke-Run -m math_posttraining.pilot @ModelArgs @Eval --adapter "$Run/grpo" --output "$Run/grpo.jsonl"
        Invoke-Run -m math_posttraining.controlled --input $Run --output "$Run/analysis"
    }
}
