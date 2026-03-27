A powerful, Streamlit-based toolset designed to analyze customer reviews, perform keyword-based categorization, and automatically expand its intelligence using labeled datasets. This project is ideal for CX (Customer Experience) teams and data analysts looking to automate sentiment or category tagging.

Key Features
Smart CSV Processing: Automatically detects encoding (UTF-8, ISO-8859-9, etc.) and delimiters (comma, semicolon, tab).
Keyword-Based Categorization: Maps reviews to buckets like "Hygiene", "Taste", "Service", etc., using flexible regex patterns.
Automatic Training (Trainer): Upload a labeled CSV (review + correct category), and the system will automatically extract new keywords to expand the logic.
Fuzzy Matching: Uses RapidFuzz to handle typos and variations in customer feedback.
Dynamic Export: Download analysis results or export the updated categorization logic as a new Python file or JSON.

File Structure & VariantsThe repository contains three specific versions of the application, each serving a different stage of the workflow:FilePurposeKey Featureapp.pyBase TrainerThe original version. Used to train the model and generate a patched .py file.app_patched_merged.pyRuntime JSON ExportFocused on flexibility. Allows you to download the updated keyword dictionary as a JSON file.app_patched_trained.pyDeployed ModelThe "Final" version. It contains a pre-expanded KW dictionary with high-coverage rules.🛠️ InstallationClone the repository:Bashgit clone https://github.com/yourusername/one-app-v2.git
cd one-app-v2
Install dependencies:Bashpip install pandas streamlit rapidfuzz
Run the application:Bashstreamlit run app.py

How to Use
1. Analysis ModeUpload your raw review file (CSV).Map the column containing the reviews.Click "Start Analysis" to see categorization results and charts.
2. Keyword BuilderManage existing categories and keywords manually.Identify which words trigger specific buckets.
3. Training Mode (Automated Learning)Go to the "Trainer" tab.Upload a "Labeled CSV" (one column for text, one for the true category).The system analyzes patterns in the text that are unique to those categories.Download the Patched App to keep the newly "learned" rules permanently.
  
 Technologies Used
 Python 3.x
 Streamlit: For the interactive web interface.
 Pandas: High-performance data manipulation.
 RapidFuzz: Advanced string matching and similarity.
 Regex (re): Complex pattern matching for keyword extraction.
