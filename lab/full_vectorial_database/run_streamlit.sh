while true; do
  streamlit run app_query_all_database.py \
    --server.address=0.0.0.0 --server.port=8501
  echo "Streamlit crashed – restarting in 10 s" >&2
  sleep 10
done