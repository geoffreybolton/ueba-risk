# UEBA Risk

A Windows UEBA prototype.

The agent tails Sysmon events, adds a few features (rolling counts, first-seen flags, TI hits), scores them, and prints a risk per event with an action: `LOG`, `CONTAIN`, or `BLOCK`.

## Project structure

```text
agent/                Sysmon listener, feature building, and scoring
  agent.py            main entry point
  listener_sysmon.py  Sysmon subscription and XML parsing
  windows.py          rolling window counters
  ti_bloom.py         threat intel lookups (Bloom filters or text lists)
  scorer.py           model scoring, calibration, and risk fusion
  artifacts/          model and TI bundles used by the agent

backend/              scripts to generate artifacts
  ti_ingest.py        build TI bundle (TXT or TAXII/STIX)
  train_gbm.py        train demo model and export ONNX and calibrator
  train_seq_ae.py     example sequence AE training (not used by agent runtime)
  dist_model/         example model outputs
  dist_ti/            example TI outputs
  sources/            sample TI inputs

tests/                pytest sanity tests
sysmon-min.xml        Sysmon config
pytest.ini            pytest config
```

## Prereqs

- Windows 10/11
- Python 3.11+
- Sysmon installed and writing to `Microsoft-Windows-Sysmon/Operational`
- Run the agent from an elevated shell (Administrator)

## Sysmon setup

From an elevated PowerShell:

```powershell
winget install --id=Microsoft.Sysinternals.Sysmon -e

# Install (or reinstall) Sysmon
Sysmon -accepteula -i

# Apply this repo's minimal config (adjust the path)
Sysmon -c C:\path\to\repo\sysmon-min.xml

# Sanity check
Get-WinEvent -LogName "Microsoft-Windows-Sysmon/Operational" -MaxEvents 5 |
  Select-Object TimeCreated, Id | Format-Table -Auto
```

## Install

From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r agent\requirements.txt
pip install -r backend\requirements.txt
```

All dependencies are listed in the requirement files.

## Run the agent

```powershell
cd agent
python agent.py
```

Generate a couple events (open Notepad, run a DNS lookup, etc.). You should see output like:

```text
2025-11-11T18:55:53.9123913Z id=22 risk=0.950 (raw=1.000) action=BLOCK img=... pid=... ti=1.0 domain=malicious.example
```

## (Optional) Rebuild artifacts

The repo already includes demo artifacts in `agent/artifacts/`. If you want to regenerate them:

```powershell
cd backend

python .\ti_ingest.py --from-files sources\domains.txt sources\sha256.txt --out dist_ti
python .\train_gbm.py --demo --out dist_model

cd ..
Copy-Item .\backend\dist_model\* .\agent\artifacts\ -Force
Copy-Item .\backend\dist_ti\*    .\agent\artifacts\ -Force
```

## Tests

From the repo root:

```powershell
pip install pytest
pytest
```

Tests cover artifacts shape checks, rolling window behavior, import and contract smoke tests, and XML parsing for sysmon-min.xml.

## License

MIT. See `LICENSE`.
