#!/bin/bash
# Create this Mac's self-signed certificate for development builds.
#
# macOS ties microphone and screen recording permissions to an app's signature. An ad-hoc
# signature changes on every build, so macOS asks again. A fixed certificate keeps them.
#
# Run once on each Mac that builds the app: npm run setup:signing
# The private key stays in the login keychain. Never commit it: anyone who has it can sign
# an app that inherits the permissions granted to this one.
set -euo pipefail

NAME="${DEV_CERT_NAME:-MyTranslator Dev}"
KEYCHAIN="${DEV_KEYCHAIN:-$HOME/Library/Keychains/login.keychain-db}"
ENV_FILE="${DEV_ENV_FILE:-$(cd "$(dirname "$0")/.." && pwd)/.env}"

if [[ "$(uname)" != "Darwin" ]]; then
  echo "Only macOS builds need this certificate." >&2
  exit 1
fi

if security find-identity -p codesigning "$KEYCHAIN" | grep -qF "\"$NAME\""; then
  echo "Certificate \"$NAME\" already exists. Keeping it."
else
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  cat > "$work/cert.conf" <<EOF
[req]
distinguished_name = subject
x509_extensions = extensions
prompt = no
[subject]
CN = $NAME
[extensions]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
EOF
  # Use the system LibreSSL. OpenSSL 3 writes PKCS#12 files that `security` cannot import.
  /usr/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$work/cert.conf" \
    -keyout "$work/key.pem" -out "$work/cert.pem" 2>/dev/null
  password="$(/usr/bin/openssl rand -hex 16)"
  PASSWORD="$password" /usr/bin/openssl pkcs12 -export -name "$NAME" -passout env:PASSWORD \
    -inkey "$work/key.pem" -in "$work/cert.pem" -out "$work/cert.p12"
  security import "$work/cert.p12" -k "$KEYCHAIN" -P "$password" -T /usr/bin/codesign
  echo "Created certificate \"$NAME\"."
fi

# Keep any value that is already set.
add_env() {
  if ! grep -qE "^[[:space:]]*$1=" "$ENV_FILE" 2>/dev/null; then
    if [[ -s "$ENV_FILE" && -n "$(tail -c 1 "$ENV_FILE")" ]]; then
      echo >> "$ENV_FILE"
    fi
    echo "$1=$2" >> "$ENV_FILE"
  fi
}
add_env APP_IDENTIFIER com.personal.translator.dev
add_env APP_SIGNING_IDENTITY "$NAME"

echo "Development builds now use:"
grep -E '^[[:space:]]*APP_(IDENTIFIER|SIGNING_IDENTITY)=' "$ENV_FILE"
echo "If macOS asks to use the key during a build, enter your password and choose Always Allow."
