import camelot
import os
import time

# Point to dataset folder correctly
dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")
pdf_path = os.path.join(dataset_dir, "cmh-2022-0365.pdf")

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

print(f"Reading PDF: {pdf_path}")

# Use stream flavor (less temp-file lock issues than lattice)
try:
    tables = camelot.read_pdf(pdf_path, pages="1", flavor="stream")
    
    # Optional: small delay for Windows file lock release
    time.sleep(0.5)

    print(f"✅ Found {tables.n} tables")
    for i, table in enumerate(tables):
        df = table.df
        print(f"\n--- Table {i+1} ---")
        print(df)

        # Save as CSV
        out_csv = os.path.join(dataset_dir, f"table_{i+1}.csv")
        df.to_csv(out_csv, index=False)
        print(f"📁 Saved table {i+1} -> {out_csv}")

except Exception as e:
    print(f"❌ Error extracting tables: {e}")
