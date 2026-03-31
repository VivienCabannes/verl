"""Convert MiniF2F JSONL to verl-compatible parquet format."""

import json
import pandas as pd
import sys


def convert(input_jsonl: str, output_parquet: str, data_source: str = "lean_proving"):
    records = []
    with open(input_jsonl) as f:
        for line in f:
            entry = json.loads(line)
            name = entry["name"]
            header = entry["header"]
            formal_statement = entry["formal_statement"]
            informal_statement = entry.get("informal_statement", "")

            # Build prompt in chat format
            user_content = f"Prove this theorem in Lean 4:\n\n{header}{formal_statement}"
            if informal_statement:
                # Strip trailing "-/\n" from informal statement if present
                clean_informal = informal_statement.rstrip().removesuffix("-/").rstrip()
                user_content += f"\n\nInformal description: {clean_informal}"

            prompt = [{"role": "user", "content": user_content}]

            records.append({
                "data_source": data_source,
                "prompt": prompt,
                "ability": "lean_proving",
                "reward_model": {"ground_truth": formal_statement, "style": "rule"},
                "extra_info": {
                    "name": name,
                    "header": header,
                    "formal_statement": formal_statement,
                    "lean_project_dir": "/storage/home/vivc/code/fort/template",
                    "compile_timeout": 120.0,
                },
            })

    df = pd.DataFrame(records)
    df.to_parquet(output_parquet, index=False)
    print(f"Wrote {len(df)} records to {output_parquet}")
    print(f"Columns: {list(df.columns)}")
    print(f"Sample prompt (first 200 chars): {str(df.iloc[0]['prompt'])[:200]}")


if __name__ == "__main__":
    # Convert easy63 as training set
    convert(
        "/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_test_easy63.jsonl",
        "/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_verl_train.parquet",
    )
    # Convert valid as test set
    convert(
        "/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_valid.jsonl",
        "/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_verl_test.parquet",
    )
