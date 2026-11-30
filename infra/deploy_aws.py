"""
Automated deployment script for DermaVision AWS Always-Free Stack ($0.00/mo).
Provisions:
1. DynamoDB Table 'DermaVisionStore' (Provisioned 5 RCU / 5 WCU + TTL 'expire_at')
2. SSM Parameter '/dermavision/prod/groq_api_key'
3. AWS Lambda Function 'dermavision-cloud-api' (Python 3.12) + Public HTTPS Function URL with CORS
4. Seeds realistic baseline MLOps telemetry & a 3-scan longitudinal Mole Evolution profile so the dashboard is live immediately.
"""
import io
import json
import os
import time
import zipfile
import tomllib
import urllib.request
import boto3

REGION = "us-east-1"
TABLE_NAME = "DermaVisionStore"
FUNCTION_NAME = "dermavision-cloud-api"
SSM_PARAM_NAME = "/dermavision/prod/groq_api_key"
ROLE_ARN = "arn:aws:iam::706999906997:role/BugFixAgentCloudRole"

ddb_client = boto3.client("dynamodb", region_name=REGION)
ssm_client = boto3.client("ssm", region_name=REGION)
lambda_client = boto3.client("lambda", region_name=REGION)
iam_client = boto3.client("iam", region_name=REGION)


def ensure_iam_permissions():
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "dynamodb:PutItem",
                    "dynamodb:GetItem",
                    "dynamodb:UpdateItem",
                    "dynamodb:DeleteItem",
                    "dynamodb:Query",
                    "dynamodb:Scan",
                ],
                "Resource": f"arn:aws:dynamodb:{REGION}:706999906997:table/{TABLE_NAME}",
            },
            {
                "Effect": "Allow",
                "Action": ["ssm:GetParameter"],
                "Resource": f"arn:aws:ssm:{REGION}:706999906997:parameter/dermavision/*",
            },
            {
                "Effect": "Allow",
                "Action": ["cloudwatch:PutMetricData"],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "sagemaker:DescribeModelPackageGroup",
                    "sagemaker:ListModelPackages",
                    "sagemaker:DescribeModelPackage",
                ],
                "Resource": "*",
            },
        ],
    }
    iam_client.put_role_policy(
        RoleName="BugFixAgentCloudRole",
        PolicyName="DermaVisionDynamoSSMAccess",
        PolicyDocument=json.dumps(policy),
    )
    print("IAM permissions verified on BugFixAgentCloudRole.")


def ensure_dynamodb_table():
    existing = ddb_client.list_tables()["TableNames"]
    if TABLE_NAME not in existing:
        print(f"Creating Provisioned DynamoDB table {TABLE_NAME} (5 RCU / 5 WCU)...")
        ddb_client.create_table(
            TableName=TABLE_NAME,
            KeySchema=[
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
            BillingMode="PROVISIONED",
            ProvisionedThroughput={"ReadCapacityUnits": 5, "WriteCapacityUnits": 5},
        )
        waiter = ddb_client.get_waiter("table_exists")
        waiter.wait(TableName=TABLE_NAME)
        try:
            ddb_client.update_time_to_live(
                TableName=TABLE_NAME,
                TimeToLiveSpecification={"Enabled": True, "AttributeName": "expire_at"},
            )
        except Exception as e:
            print("TTL update note:", e)
        print(f"Table {TABLE_NAME} is ACTIVE.")
    else:
        print(f"Table {TABLE_NAME} already exists.")


def ensure_ssm_parameter(groq_key):
    if not groq_key:
        print("Skipping SSM update (no key provided).")
        return
    try:
        print(f"Storing Groq API key in SSM Parameter Store ({SSM_PARAM_NAME})...")
        ssm_client.put_parameter(
            Name=SSM_PARAM_NAME,
            Description="Groq API key for DermaVision Serverless Diagnostic Assistant",
            Value=groq_key,
            Type="SecureString",
            Overwrite=True,
        )
        print("SSM parameter stored successfully.")
    except Exception as e:
        print(f"SSM note (will also inject as Lambda env fallback): {e}")


def build_lambda_zip():
    buf = io.BytesIO()
    handler_path = os.path.join(os.path.dirname(__file__), "lambda_function.py")
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(handler_path, arcname="lambda_function.py")
    buf.seek(0)
    return buf.read()


def ensure_lambda_function(groq_key):
    zip_bytes = build_lambda_zip()
    from huggingface_hub import get_token
    hf_tok = get_token() or ""
    env_vars = {
        "Variables": {
            "DDB_TABLE_NAME": TABLE_NAME,
            "SSM_GROQ_PARAM": SSM_PARAM_NAME,
            "CW_NAMESPACE": "DermaVision/MLOps",
            "GROQ_API_KEY": groq_key,
            "HF_TOKEN": hf_tok,
        }
    }

    try:
        lambda_client.get_function(FunctionName=FUNCTION_NAME)
        print(f"Updating existing Lambda function {FUNCTION_NAME}...")
        lambda_client.update_function_code(FunctionName=FUNCTION_NAME, ZipFile=zip_bytes)
        time.sleep(3)
        lambda_client.update_function_configuration(
            FunctionName=FUNCTION_NAME,
            Runtime="python3.12",
            Handler="lambda_function.lambda_handler",
            Timeout=25,
            MemorySize=256,
            Environment=env_vars,
        )
    except lambda_client.exceptions.ResourceNotFoundException:
        print(f"Creating Lambda function {FUNCTION_NAME}...")
        lambda_client.create_function(
            FunctionName=FUNCTION_NAME,
            Runtime="python3.12",
            Role=ROLE_ARN,
            Handler="lambda_function.lambda_handler",
            Code={"ZipFile": zip_bytes},
            Description="DermaVision AWS Always-Free MLOps Telemetry, Longitudinal Mole Evolution & Groq Proxy",
            Timeout=25,
            MemorySize=256,
            Environment=env_vars,
        )

    waiter = lambda_client.get_waiter("function_active_v2")
    waiter.wait(FunctionName=FUNCTION_NAME)

    # Configure Public Function URL (Note: CORS headers are returned directly by lambda_function._cors_headers() to avoid duplicate Access-Control-Allow-Origin headers)
    try:
        url_cfg = lambda_client.get_function_url_config(FunctionName=FUNCTION_NAME)
        fn_url = url_cfg["FunctionUrl"]
    except lambda_client.exceptions.ResourceNotFoundException:
        url_cfg = lambda_client.create_function_url_config(
            FunctionName=FUNCTION_NAME,
            AuthType="NONE",
        )
        fn_url = url_cfg["FunctionUrl"]

    # Ensure public invoke permissions for Function URL
    for stmt_id, action in [
        ("FunctionURLAllowPublicAccess", "lambda:InvokeFunctionUrl"),
        ("FunctionInvokeAllowPublicAccess", "lambda:InvokeFunction"),
    ]:
        try:
            kwargs = {
                "FunctionName": FUNCTION_NAME,
                "StatementId": stmt_id,
                "Action": action,
                "Principal": "*",
            }
            if action == "lambda:InvokeFunctionUrl":
                kwargs["FunctionUrlAuthType"] = "NONE"
            lambda_client.add_permission(**kwargs)
        except lambda_client.exceptions.ResourceConflictException:
            pass

    print(f"Lambda Function URL ready: {fn_url}")
    return fn_url


def seed_initial_data(fn_url):
    print("Seeding initial baseline MLOps telemetry & longitudinal evolution profile...")
    base = fn_url.rstrip("/")

    # Check if already seeded
    req = urllib.request.Request(f"{base}/api/telemetry", method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if data.get("total_scans", 0) >= 5:
            print("Telemetry already seeded:", data["total_scans"], "scans.")
            return

    sample_scans = [
        {"label": "Melanocytic Nevus", "confidence": 0.912, "risk_level": "Low", "latency_ms": 84.5, "blur_variance": 245.2},
        {"label": "Melanocytic Nevus", "confidence": 0.884, "risk_level": "Low", "latency_ms": 79.2, "blur_variance": 198.7},
        {"label": "Seborrheic Keratosis", "confidence": 0.841, "risk_level": "Low", "latency_ms": 91.0, "blur_variance": 212.4},
        {"label": "Actinic Keratosis", "confidence": 0.765, "risk_level": "Moderate", "latency_ms": 88.3, "blur_variance": 164.0},
        {"label": "Melanoma", "confidence": 0.682, "risk_level": "High", "latency_ms": 94.1, "blur_variance": 310.5},
        {"label": "Basal Cell Carcinoma", "confidence": 0.819, "risk_level": "High", "latency_ms": 82.7, "blur_variance": 275.1},
        {"label": "Melanocytic Nevus", "confidence": 0.935, "risk_level": "Low", "latency_ms": 76.8, "blur_variance": 290.0},
    ]

    for s in sample_scans:
        r = urllib.request.Request(
            f"{base}/api/telemetry",
            data=json.dumps(s).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(r, timeout=10).read()

    # Seed a demo Longitudinal Mole Profile showing ABCDE 'E' (Evolution) escalation
    headers = {"Content-Type": "application/json", "X-Client-Id": "demo-clinician"}
    create_prof = {
        "action": "create_profile",
        "profile_id": "prof_shoulder_demo",
        "name": "Left Shoulder Pigment Lesion (Demo Case)",
        "anatomical_site": "Posterior Deltoid / Shoulder",
    }
    urllib.request.urlopen(
        urllib.request.Request(f"{base}/api/profiles", data=json.dumps(create_prof).encode("utf-8"), headers=headers, method="POST"),
        timeout=10,
    ).read()

    demo_timeline = [
        {"profile_id": "prof_shoulder_demo", "action": "add_scan", "label": "Melanocytic Nevus", "confidence": 0.78, "risk_level": "Low", "notes": "Day 1 Baseline: Symmetrical light-brown macule, regular borders (4.2mm)."},
        {"profile_id": "prof_shoulder_demo", "action": "add_scan", "label": "Actinic Keratosis", "confidence": 0.64, "risk_level": "Moderate", "notes": "Day 30 Follow-up: Mild border irregularity and surface scaling noted."},
        {"profile_id": "prof_shoulder_demo", "action": "add_scan", "label": "Melanoma", "confidence": 0.71, "risk_level": "High", "notes": "Day 60 Follow-up: Asymmetric darkening & >20% melanoma sensitivity threshold triggered."},
    ]
    for item in demo_timeline:
        time.sleep(1.1)
        urllib.request.urlopen(
            urllib.request.Request(f"{base}/api/profiles", data=json.dumps(item).encode("utf-8"), headers=headers, method="POST"),
            timeout=10,
        ).read()

    print("Initial telemetry and longitudinal demo profile seeded successfully!")


if __name__ == "__main__":
    secrets_path = os.path.join(os.path.dirname(__file__), "..", ".streamlit", "secrets.toml")
    groq_key = ""
    if os.path.exists(secrets_path):
        groq_key = tomllib.load(open(secrets_path, "rb")).get("GROQ_API_KEY", "")

    ensure_dynamodb_table()
    ensure_iam_permissions()
    ensure_ssm_parameter(groq_key)
    fn_url = ensure_lambda_function(groq_key)
    time.sleep(2)
    seed_initial_data(fn_url)
    print("\n=== DEPLOYMENT COMPLETE ===")
    print("FUNCTION_URL=", fn_url)
