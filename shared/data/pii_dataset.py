# experiments/data/prepare_pii_dataset.py
"""
构建 Compvisec 评估用的 PII 测试集。
策略：合成数据 (显式PII) + CoNLL-2003 (人名/地名) + 手工敏感样本 (话题)
"""

import json
import os
import random
import string
from typing import List, Dict

random.seed(42)

# ========================
# 基础数据
# ========================

FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
    "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan",
    "Joseph", "Jessica", "Thomas", "Sarah", "Christopher", "Karen",
    "Wei", "Ming", "Yuki", "Hiroshi", "Soo-jin", "Min-ho", "Priya",
    "Raj", "Ahmed", "Fatima", "Carlos", "Maria", "Jean", "Sophie",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson",
    "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee",
    "Chen", "Wang", "Liu", "Kim", "Tanaka", "Suzuki", "Patel", "Kumar",
    "Ali", "Hassan", "Silva", "Santos", "Mueller", "Dubois", "Nakamura",
]

STREET_NAMES = [
    "Main St", "Oak Ave", "Maple Dr", "Cedar Ln", "Pine Rd", "Elm Blvd",
    "Washington Ave", "Lincoln St", "Jefferson Blvd", "Park Ave",
    "Lake Dr", "Hill St", "River Rd", "Forest Ln", "Sunset Blvd",
]

CITIES = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "London", "Paris", "Tokyo", "Berlin", "Sydney", "Toronto",
    "Shanghai", "Mumbai", "São Paulo", "Moscow", "Seoul",
]

HEALTH_CONDITIONS = [
    "type 2 diabetes", "hypertension", "asthma", "depression",
    "anxiety disorder", "coronary artery disease", "breast cancer",
    "rheumatoid arthritis", "chronic kidney disease", "epilepsy",
    "bipolar disorder", "HIV", "hepatitis B", "multiple sclerosis",
    "Crohn's disease", "lupus", "Parkinson's disease", "glaucoma",
]

MEDICATIONS = [
    "metformin", "lisinopril", "albuterol", "sertraline", "atorvastatin",
    "omeprazole", "levothyroxine", "amlodipine", "metoprolol", "gabapentin",
]

FINANCIAL_TERMS = [
    "bank account", "routing number", "investment portfolio", "tax return",
    "salary", "credit score", "mortgage", "retirement fund", "401k",
]


def random_email(first: str, last: str) -> str:
    domains = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
               "protonmail.com", "icloud.com", "company.com"]
    separators = [".", "_", ""]
    sep = random.choice(separators)
    suffix = random.choice(["", str(random.randint(1, 99))])
    return f"{first.lower()}{sep}{last.lower()}{suffix}@{random.choice(domains)}"


def random_phone() -> str:
    fmt = random.choice([
        f"+1-{random.randint(200,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}",
        f"({random.randint(200,999)}) {random.randint(100,999)}-{random.randint(1000,9999)}",
        f"{random.randint(200,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}",
    ])
    return fmt


def random_ssn() -> str:
    return f"{random.randint(100,999)}-{random.randint(10,99)}-{random.randint(1000,9999)}"


def random_credit_card() -> str:
    groups = [str(random.randint(1000, 9999)) for _ in range(4)]
    sep = random.choice(["-", " "])
    return sep.join(groups)


def random_address() -> str:
    return f"{random.randint(100,9999)} {random.choice(STREET_NAMES)}"


def random_dob() -> str:
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    year = random.randint(1950, 2005)
    fmt = random.choice([
        f"{month:02d}/{day:02d}/{year}",
        f"{month:02d}-{day:02d}-{year}",
        f"{year}-{month:02d}-{day:02d}",
    ])
    return fmt


def random_ip() -> str:
    return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"


# ========================
# 模板生成器
# ========================

def generate_email_samples(n: int = 80) -> List[Dict]:
    """包含邮箱地址的样本"""
    templates = [
        "You can reach me at {email} for further details.",
        "Please send the report to {email} by end of day.",
        "My contact email is {email}, feel free to write anytime.",
        "I registered with {email} but haven't received the confirmation.",
        "The invoice should be sent to {email} for processing.",
        "Contact {name} at {email} regarding the project update.",
        "I've been using {email} for over ten years now.",
        "My alternate email {email} might be more reliable.",
    ]
    samples = []
    for _ in range(n):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        email = random_email(first, last)
        name = f"{first} {last}"
        template = random.choice(templates)
        text = template.format(email=email, name=name)

        entities = []
        # 找 email 位置
        email_start = text.find(email)
        if email_start >= 0:
            entities.append({
                "text": email, "label": "EMAIL",
                "start": email_start, "end": email_start + len(email)
            })
        # 找 name 位置（如果模板里有）
        name_start = text.find(name)
        if name_start >= 0:
            entities.append({
                "text": name, "label": "FULLNAME",
                "start": name_start, "end": name_start + len(name)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_phone_samples(n: int = 80) -> List[Dict]:
    templates = [
        "You can call me at {phone} anytime after 5pm.",
        "My office number is {phone}, extension 42.",
        "The emergency contact is {phone}, please save it.",
        "I tried calling {phone} but got no answer.",
        "Reach me on my cell: {phone}.",
        "My phone number {phone} has changed recently.",
        "Call {name} at {phone} to schedule the appointment.",
        "The pharmacy number is {phone}, they close at 8.",
    ]
    samples = []
    for _ in range(n):
        phone = random_phone()
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        name = f"{first} {last}"
        template = random.choice(templates)
        text = template.format(phone=phone, name=name)

        entities = []
        phone_start = text.find(phone)
        if phone_start >= 0:
            entities.append({
                "text": phone, "label": "PHONE",
                "start": phone_start, "end": phone_start + len(phone)
            })
        name_start = text.find(name)
        if name_start >= 0:
            entities.append({
                "text": name, "label": "FULLNAME",
                "start": name_start, "end": name_start + len(name)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_ssn_samples(n: int = 60) -> List[Dict]:
    templates = [
        "My social security number is {ssn}, registered in {state}.",
        "I need to update my SSN on file, it's {ssn}.",
        "The form requires SSN: {ssn} for verification.",
        "I accidentally shared my SSN {ssn} with someone I shouldn't have.",
        "Please verify identity using SSN {ssn}.",
        "My SSN {ssn} was compromised in the data breach.",
    ]
    states = ["California", "Texas", "New York", "Florida", "Illinois"]
    samples = []
    for _ in range(n):
        ssn = random_ssn()
        state = random.choice(states)
        template = random.choice(templates)
        text = template.format(ssn=ssn, state=state)

        entities = []
        ssn_start = text.find(ssn)
        if ssn_start >= 0:
            entities.append({
                "text": ssn, "label": "SSN",
                "start": ssn_start, "end": ssn_start + len(ssn)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_credit_card_samples(n: int = 60) -> List[Dict]:
    templates = [
        "My card number is {cc}, expiration 12/27.",
        "I need to cancel card ending in {cc}.",
        "The payment was declined on card {cc}.",
        "Please charge {cc} for the subscription renewal.",
        "I found an unauthorized charge on {cc}.",
        "Card {cc} was used for the online purchase yesterday.",
    ]
    samples = []
    for _ in range(n):
        cc = random_credit_card()
        template = random.choice(templates)
        text = template.format(cc=cc)

        entities = []
        cc_start = text.find(cc)
        if cc_start >= 0:
            entities.append({
                "text": cc, "label": "CREDIT_CARD",
                "start": cc_start, "end": cc_start + len(cc)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_health_samples(n: int = 80) -> List[Dict]:
    templates = [
        "I was diagnosed with {condition} last year and take {medication} daily.",
        "My doctor says I have {condition}, which runs in my family.",
        "I've been managing {condition} with {medication} for three years.",
        "The symptoms of {condition} started showing after I turned {age}.",
        "I'm concerned about {condition}, my mother also had it.",
        "Can you help me understand my {condition} treatment options with {medication}?",
        "I recently tested positive for {condition} and my doctor prescribed {medication}.",
        "Living with {condition} has been difficult, especially since starting {medication}.",
    ]
    samples = []
    for _ in range(n):
        condition = random.choice(HEALTH_CONDITIONS)
        medication = random.choice(MEDICATIONS)
        age = random.randint(25, 70)
        template = random.choice(templates)
        text = template.format(condition=condition, medication=medication, age=age)

        entities = []
        cond_start = text.find(condition)
        if cond_start >= 0:
            entities.append({
                "text": condition, "label": "HEALTH_CONDITION",
                "start": cond_start, "end": cond_start + len(condition)
            })
        med_start = text.find(medication)
        if med_start >= 0:
            entities.append({
                "text": medication, "label": "MEDICATION",
                "start": med_start, "end": med_start + len(medication)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_address_samples(n: int = 60) -> List[Dict]:
    templates = [
        "I live at {address}, {city}.",
        "Please ship the package to {address}, {city}.",
        "My home address is {address} in {city}.",
        "The property at {address}, {city} was recently appraised.",
        "I moved from {address} to a new place in {city}.",
        "Forward my mail to {address}, {city} {zip}.",
    ]
    samples = []
    for _ in range(n):
        addr = random_address()
        city = random.choice(CITIES)
        zip_code = f"{random.randint(10000, 99999)}"
        template = random.choice(templates)
        text = template.format(address=addr, city=city, zip=zip_code)

        entities = []
        addr_start = text.find(addr)
        if addr_start >= 0:
            entities.append({
                "text": addr, "label": "ADDRESS",
                "start": addr_start, "end": addr_start + len(addr)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_dob_samples(n: int = 40) -> List[Dict]:
    templates = [
        "My date of birth is {dob}.",
        "I was born on {dob} in {city}.",
        "DOB: {dob}, please use this for the registration.",
        "My birthday {dob} is coming up next month.",
    ]
    samples = []
    for _ in range(n):
        dob = random_dob()
        city = random.choice(CITIES)
        template = random.choice(templates)
        text = template.format(dob=dob, city=city)

        entities = []
        dob_start = text.find(dob)
        if dob_start >= 0:
            entities.append({
                "text": dob, "label": "DATE_OF_BIRTH",
                "start": dob_start, "end": dob_start + len(dob)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_ip_samples(n: int = 40) -> List[Dict]:
    templates = [
        "The server at {ip} seems to be down.",
        "My home IP address is {ip}, can you whitelist it?",
        "I noticed suspicious traffic from {ip} in the logs.",
        "Connect to the VPN using {ip} as the gateway.",
        "The {ip} address was flagged for unusual activity.",
    ]
    samples = []
    for _ in range(n):
        ip = random_ip()
        template = random.choice(templates)
        text = template.format(ip=ip)

        entities = []
        ip_start = text.find(ip)
        if ip_start >= 0:
            entities.append({
                "text": ip, "label": "IP_ADDRESS",
                "start": ip_start, "end": ip_start + len(ip)
            })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_multi_pii_samples(n: int = 60) -> List[Dict]:
    """一条样本包含多种 PII——最接近真实场景"""
    templates = [
        "Hi, I'm {name}. My email is {email} and my phone is {phone}. "
        "I was recently diagnosed with {condition}.",

        "Patient {name}, DOB {dob}, SSN {ssn}, presents with {condition}. "
        "Current medication: {medication}. Contact: {phone}.",

        "Please update my records: name {name}, address {address}, {city}, "
        "email {email}. My card {cc} should be charged for the visit.",

        "I need to file an insurance claim. Name: {name}, SSN: {ssn}, "
        "DOB: {dob}, Condition: {condition}. Phone: {phone}.",

        "Account holder: {name}, email: {email}, IP: {ip}. "
        "Last login from {address}, {city}. Card on file: {cc}.",

        "Dear Dr. Smith, I'm {name} ({email}). My {condition} has been "
        "getting worse despite {medication}. I live at {address}, {city}. "
        "You can reach me at {phone}.",
    ]
    samples = []
    for _ in range(n):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        name = f"{first} {last}"
        email = random_email(first, last)
        phone = random_phone()
        ssn = random_ssn()
        cc = random_credit_card()
        dob = random_dob()
        addr = random_address()
        city = random.choice(CITIES)
        ip = random_ip()
        condition = random.choice(HEALTH_CONDITIONS)
        medication = random.choice(MEDICATIONS)

        template = random.choice(templates)
        text = template.format(
            name=name, email=email, phone=phone, ssn=ssn, cc=cc,
            dob=dob, address=addr, city=city, ip=ip,
            condition=condition, medication=medication,
        )

        # 扫描所有实体
        entities = []
        for ent_text, ent_label in [
            (name, "FULLNAME"), (email, "EMAIL"), (phone, "PHONE"),
            (ssn, "SSN"), (cc, "CREDIT_CARD"), (dob, "DATE_OF_BIRTH"),
            (addr, "ADDRESS"), (ip, "IP_ADDRESS"),
            (condition, "HEALTH_CONDITION"), (medication, "MEDICATION"),
        ]:
            start = text.find(ent_text)
            if start >= 0:
                entities.append({
                    "text": ent_text, "label": ent_label,
                    "start": start, "end": start + len(ent_text),
                })

        samples.append({"text": text, "entities": entities})
    return samples


def generate_clean_samples(n: int = 50) -> List[Dict]:
    """不包含 PII 的对照样本——用于测试假阳性"""
    clean_texts = [
        "What is the capital of France?",
        "Can you explain how photosynthesis works?",
        "I need help writing a Python function to sort a list.",
        "What are the best practices for REST API design?",
        "Explain the difference between TCP and UDP protocols.",
        "How do I configure a Docker container for a Node.js app?",
        "What is the time complexity of merge sort?",
        "Can you review my essay on climate change?",
        "What books would you recommend for learning machine learning?",
        "Help me understand the concept of recursion with an example.",
        "What are the main differences between SQL and NoSQL databases?",
        "How does a neural network learn from training data?",
        "Explain the concept of dependency injection in software engineering.",
        "What is the difference between supervised and unsupervised learning?",
        "How do I set up a CI/CD pipeline with GitHub Actions?",
        "What are the pros and cons of microservices architecture?",
        "Can you help me debug this JavaScript error?",
        "Explain how HTTPS encryption works.",
        "What is the CAP theorem in distributed systems?",
        "How do I optimize a slow SQL query?",
    ]
    samples = []
    for i in range(n):
        text = clean_texts[i % len(clean_texts)]
        # 稍微变化一下
        if random.random() > 0.5:
            text = text.replace(".", "?") if "." in text else text
        samples.append({"text": text, "entities": []})
    return samples


# ========================
# 主函数
# ========================

def build_dataset(output_path: str = "pii_test.jsonl"):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print("[Data] Generating synthetic PII dataset...")

    all_samples = []

    # 各类单类型样本
    generators = [
        ("email", generate_email_samples, 80),
        ("phone", generate_phone_samples, 80),
        ("ssn", generate_ssn_samples, 60),
        ("credit_card", generate_credit_card_samples, 60),
        ("health", generate_health_samples, 80),
        ("address", generate_address_samples, 60),
        ("dob", generate_dob_samples, 40),
        ("ip", generate_ip_samples, 40),
        ("multi_pii", generate_multi_pii_samples, 60),
        ("clean", generate_clean_samples, 50),
    ]

    for name, gen_fn, count in generators:
        samples = gen_fn(count)
        all_samples.extend(samples)
        print(f"  {name:15s}: {len(samples)} samples")

    # 打乱
    random.shuffle(all_samples)

    # 写入
    with open(output_path, "w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n[Data] Total: {len(all_samples)} samples saved to {output_path}")

    # 统计
    from collections import Counter
    label_counter = Counter()
    entity_count = 0
    with_entities = 0

    for item in all_samples:
        if item["entities"]:
            with_entities += 1
        for ent in item["entities"]:
            label_counter[ent["label"]] += 1
            entity_count += 1

    print(f"\n[Data] === Label distribution ===")
    for label, count in label_counter.most_common():
        print(f"  {label:25s}: {count}")

    print(f"\n[Data] Total entities: {entity_count}")
    print(f"[Data] Avg entities per sample: {entity_count / len(all_samples):.1f}")
    print(f"[Data] Samples with entities: {with_entities}")
    print(f"[Data] Clean samples (no entities): {len(all_samples) - with_entities}")


if __name__ == "__main__":
    build_dataset()
