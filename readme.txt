to delete existing results: python delete_results.L0.py

run all six stages: python run.py "D:\Drive D\projects all mixed\vayumitra\stats\data_stats\hourly.csv"
or run python run.py and enter the dataset path when prompted.
resume a stopped pipeline: python run.py --resume <dataset_id>

Individual commands:
command 1: python layer0_loading.py "D:\Drive D\projects all mixed\vayumitra\stats\data_stats\hourly.csv"
command 2: python layer1.py
command 3: python layer1_llm.py
command 4: python layer1_analysis.py
command 5: python layer1_qc.py
command 6: python layer1_summary.py
 
