
import os
import json
from collections import Counter

ROOT = r"D:\IE212\IE212-RAG\RETECO_DATA\track1_tempo"
OUTPUT = r"D:\IE212\IE212-RAG\track1_inspection_report.json"

SAMPLE_SIZE = 3


def inspect_jsonl(filepath):
    line_count = 0
    samples = []
    field_types = Counter()
    fields = set()

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            line_count += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if len(samples) < SAMPLE_SIZE:
                samples.append(record)

            if isinstance(record, dict):
                fields.update(record.keys())

                for key, value in record.items():
                    field_types[f"{key}: {type(value).__name__}"] += 1

    return {
        "line_count": line_count,
        "fields": sorted(fields),
        "field_types": dict(field_types),
        "samples": samples
    }


def inspect_text(filepath):
    line_count = 0
    samples = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line_count += 1

            if len(samples) < SAMPLE_SIZE:
                samples.append(line.rstrip("\n"))

    return {
        "line_count": line_count,
        "samples": samples
    }


def main():
    report = {
        "root": ROOT,
        "domains": {}
    }

    if not os.path.exists(ROOT):
        print("ERROR: Track 1 folder not found:", ROOT)
        return

    domains = sorted(
        d for d in os.listdir(ROOT)
        if os.path.isdir(os.path.join(ROOT, d))
    )

    for domain in domains:
        domain_path = os.path.join(ROOT, domain)

        domain_report = {
            "files": {}
        }

        print(f"\nInspecting domain: {domain}")

        for filename in sorted(os.listdir(domain_path)):
            filepath = os.path.join(domain_path, filename)

            if not os.path.isfile(filepath):
                continue

            size_bytes = os.path.getsize(filepath)

            file_info = {
                "size_bytes": size_bytes
            }

            if filename.endswith(".jsonl"):
                file_info.update(inspect_jsonl(filepath))

            elif filename.endswith(".txt"):
                file_info.update(inspect_text(filepath))

            elif filename.endswith(".json"):
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    file_info["structure"] = type(data).__name__

                    if isinstance(data, dict):
                        file_info["keys"] = list(data.keys())
                        file_info["samples"] = {
                            key: (
                                value[:SAMPLE_SIZE]
                                if isinstance(value, list)
                                else value
                            )
                            for key, value in list(data.items())[:SAMPLE_SIZE]
                        }

                    elif isinstance(data, list):
                        file_info["item_count"] = len(data)
                        file_info["samples"] = data[:SAMPLE_SIZE]

                except Exception as e:
                    file_info["error"] = str(e)

            domain_report["files"][filename] = file_info

            print(f"  {filename}: {size_bytes:,} bytes")

        report["domains"][domain] = domain_report

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n================================")
    print("INSPECTION COMPLETED")
    print("Report:", OUTPUT)
    print("Domains:", len(domains))
    print("================================")


if __name__ == "__main__":
    main()
