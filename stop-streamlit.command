#!/bin/bash
cd "$(dirname "$0")"
echo "Stopping Streamlit..."
lsof -tiTCP:8501 -sTCP:LISTEN | xargs kill -9 2>/dev/null
lsof -tiTCP:8502 -sTCP:LISTEN | xargs kill -9 2>/dev/null
pkill -f "streamlit run app.py" 2>/dev/null
sleep 0.5
if lsof -iTCP:8501 -sTCP:LISTEN >/dev/null 2>&1 || lsof -iTCP:8502 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Still running — try: kill -9 \$(lsof -tiTCP:8501 -sTCP:LISTEN) \$(lsof -tiTCP:8502 -sTCP:LISTEN)"
else
  echo "Stopped."
fi
sleep 1
