while true; do
  streamlit run streamlit_demo_highlight_app.py \
    --server.address=0.0.0.0 --server.port=8501
  echo "Streamlit crashed – restarting in 10 s" >&2
  sleep 10
done