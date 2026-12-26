
import numpy as np
import pandas as pd
import json

WINDOW = 64

# 1. Dinh nghia cac nhom dac trung
GROUPS = {

    "source_count": {
        "getparameter",
        "getparametervalues",
        "getparametermap",
        "getheader",
        "getheaders",
        "getcookies",
        "getquerystring",
        "getinputstream",
        "getreader",
        "readline"
    },

    "sink_count": {
        "executequery",
        "executeupdate",
        "execute",
        "exec",
        "print",
        "println",
        "write",
        "fileinputstream",
        "fileoutputstream",
        "evaluate",
        "search"
    },

    "validation_count": {
        "matches",
        "normalize",
        "canonicalize",
        "replaceall",
        "forhtml",
        "encodeforhtml",
        "escapehtml",
        "escapehtml4",
        "setstring",
        "setint",
        "preparestatement"
    },

    "condition_count": {
        "if", "else", "switch", "case"
    },

    "loop_count": {
        "for", "while", "do"
    },

    "assignment_count": {
        "="
    },

    "comparison_count": {
        "==", "!=", "<", ">", "<=", ">="
    },

    "weak_hash_literal_count": {
        '"md5"', '"md4"', '"md2"',
        '"sha1"', '"sha-1"', '"sha"'
    },

    "weak_cipher_literal_count": {
        '"des"', '"desede"', '"rc4"',
        '"arcfour"'
    },

    "random_count": {
        "random", "nextint",
        "nextdouble", "nextfloat"
    },

    "secure_random_count": {
        "securerandom"
    },

    "cookie_security_api_count": {
        "setsecure", "sethttponly"
    }
}

FEATURE_NAMES = [
    "token_count",
    *GROUPS.keys(),
    "source_before_sink_64",
    "validation_before_sink_64"
]


# 2. Trich xuat dac trung
def extract_context(X, vocab):

    id_to_token = {
        token_id: token.lower()
        for token, token_id in vocab.items()
    }

    pad_id = vocab["<PAD>"]

    features = []

    for row in X:

        tokens = [
            id_to_token.get(int(t), "<unk>")
            for t in row
            if t != pad_id
        ]

        values = [len(tokens)]

        # Dem su xuat hien cua tung nhom
        for keywords in GROUPS.values():

            count = sum(
                token in keywords
                for token in tokens
            )

            values.append(count)

        # Quan he vi tri trong cua so 64 token
        last_source = -1
        last_validation = -1

        source_sink = 0
        validation_sink = 0

        for i, token in enumerate(tokens):

            if token in GROUPS["sink_count"]:

                if (
                    last_source >= 0
                    and i - last_source <= WINDOW
                ):
                    source_sink += 1

                if (
                    last_validation >= 0
                    and i - last_validation <= WINDOW
                ):
                    validation_sink += 1

            if token in GROUPS["source_count"]:
                last_source = i

            if token in GROUPS["validation_count"]:
                last_validation = i

        values.extend([
            source_sink,
            validation_sink
        ])

        features.append(values)

    return np.asarray(
        features, dtype=np.float64
    )


# 3. Chuan hoa dac trung
def transform_context(raw, config):

    logged = np.log1p(raw)

    mean = np.asarray(config["mean"])
    scale = np.asarray(config["scale"])

    normalized = (logged - mean) / scale

    return normalized.astype(np.float32)


# 4. Doc dataset
def load_data(path):

    with np.load(path) as data:

        return {
            key: data[key]
            for key in data.files
        }


if __name__ == "__main__":

    with open(
        "vocab.json", encoding="utf-8"
    ) as f:
        vocab = json.load(f)

    train = load_data(
        "owasp_train_encoded.npz"
    )

    val = load_data(
        "owasp_val_encoded.npz"
    )

    # 5. Trich xuat Train va Validation
    train_raw = extract_context(
        train["X"], vocab
    )

    val_raw = extract_context(
        val["X"], vocab
    )

    # 6. Tinh mean va scale CHI tu Train
    train_log = np.log1p(train_raw)

    mean = train_log.mean(axis=0)
    scale = train_log.std(axis=0)

    # Tranh chia cho 0
    scale[scale == 0] = 1.0

    config = {
        "feature_names": FEATURE_NAMES,
        "window": WINDOW,
        "groups": {
            key: sorted(value)
            for key, value in GROUPS.items()
        },
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "transform": "log1p_standardize"
    }

    train_features = transform_context(
        train_raw, config
    )

    val_features = transform_context(
        val_raw, config
    )

    # 7. Kiem tra
    print("TRICH XUAT DAC TRUNG NGU CANH")

    print("So dac trung:", len(FEATURE_NAMES))

    print("Train:", train_features.shape)
    print("Validation:", val_features.shape)

    assert len(train_features) == len(train["y"])
    assert len(val_features) == len(val["y"])

    assert np.isfinite(train_features).all()
    assert np.isfinite(val_features).all()

    print("\nTHONG KE DAC TRUNG")

    statistics = pd.DataFrame({
        "feature": FEATURE_NAMES,

        "train_nonzero": (
            train_raw > 0
        ).sum(axis=0),

        "val_nonzero": (
            val_raw > 0
        ).sum(axis=0),

        "train_mean": train_raw.mean(axis=0),

        "train_std": train_raw.std(axis=0)
    })

    print(
        statistics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        "\nSo dac trung co bien thien:",
        int((train_raw.std(axis=0) > 0).sum())
    )

    # 8. Luu du lieu
    np.savez_compressed(
        "context_train.npz",
        features=train_features,
        y=train["y"],
        test_name=train["test_name"],
        group_id=train["group_id"],
        cwe=train["cwe"]
    )

    np.savez_compressed(
        "context_val.npz",
        features=val_features,
        y=val["y"],
        test_name=val["test_name"],
        group_id=val["group_id"],
        cwe=val["cwe"]
    )

    with open(
        "context_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    statistics.to_csv(
        "context_feature_statistics.csv",
        index=False
    )

    print("\nDa luu dac trung va cau hinh")

    print("TRICH XUAT DAC TRUNG THANH CONG")
