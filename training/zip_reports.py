import zipfile
import os

def create_zip(files, output_zip):
    try:
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file in files:
                if os.path.exists(file):
                    zipf.write(file, os.path.basename(file))
                else:
                    print(f"File not found: {file}")
        print(f"Successfully created ZIP: {output_zip}")
        return True
    except Exception as e:
        print(f"Failed to create ZIP: {e}")
        return False

if __name__ == "__main__":
    files_to_zip = [
        r"runs\detect\license_plate_detector\efficiency.json",
        r"runs\detect\license_plate_detector\prediction.json"
    ]
    output = r"exports\performance_reports.zip"
    create_zip(files_to_zip, output)
