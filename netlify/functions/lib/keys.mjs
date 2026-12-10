/**
 * API key storage for the hosted PARI API.
 *
 * Keys are never stored in plaintext: the record holds a SHA-256 hash plus a
 * per-key random salt, so a dump of the store cannot be replayed as a working
 * key. Lookup hashes the presented credential and compares in constant time.
 *
 * Backend: Netlify Blobs when the runtime provides it (durable, shared across
 * function instances), otherwise a file store in a temp directory, which is what
 * local tests and `netlify dev` without Blobs will use. The file store is
 * per-instance and intentionally not durable; /api/health reports which backend
 * is active so nothing silently pretends to be persistent.
 */

import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const STORE_NAME = 'pari-api-keys';
const FILE_DIR = join(tmpdir(), 'pari-api-keys');

let backendPromise = null;

function hashKey(key, salt) {
  return createHash('sha256').update(`${salt}:${key}`).digest('hex');
}

function safeEqual(a, b) {
  const left = Buffer.from(a, 'utf8');
  const right = Buffer.from(b, 'utf8');
  if (left.length !== right.length) return false;
  return timingSafeEqual(left, right);
}

async function resolveBackend() {
  if (process.env.PARI_KEY_STORE === 'file') return { kind: 'file' };
  try {
    const { getStore } = await import('@netlify/blobs');
    const store = getStore({ name: STORE_NAME, consistency: 'strong' });
    // Exercise the binding so a misconfiguration falls back instead of failing
    // on the first real request.
    await store.get('__probe__');
    return { kind: 'blobs', store };
  } catch {
    return { kind: 'file' };
  }
}

function backend() {
  if (!backendPromise) backendPromise = resolveBackend();
  return backendPromise;
}

async function readRecord(id) {
  const b = await backend();
  if (b.kind === 'blobs') {
    const value = await b.store.get(id, { type: 'json' });
    return value ?? null;
  }
  try {
    return JSON.parse(await readFile(join(FILE_DIR, `${id}.json`), 'utf8'));
  } catch {
    return null;
  }
}

async function writeRecord(record) {
  const b = await backend();
  if (b.kind === 'blobs') {
    await b.store.setJSON(record.id, record);
    return;
  }
  await mkdir(FILE_DIR, { recursive: true });
  const target = join(FILE_DIR, `${record.id}.json`);
  const temp = `${target}.${randomBytes(4).toString('hex')}.tmp`;
  await writeFile(temp, JSON.stringify(record), 'utf8');
  await rename(temp, target);
}

/** Create a key. The plaintext credential is returned exactly once. */
export async function createKey({ label, dailyLimit = 200 } = {}) {
  const secret = `pari_sk_${randomBytes(24).toString('hex')}`;
  // Records are addressed by a digest of the credential so a presented key can
  // be looked up directly, without an index or a scan of every stored key.
  const id = `key_${createHash('sha256').update(`id:${secret}`).digest('hex').slice(0, 18)}`;
  const salt = randomBytes(16).toString('hex');
  const record = {
    id,
    prefix: secret.slice(0, 15),
    hash: hashKey(secret, salt),
    salt,
    label: String(label ?? 'default').slice(0, 60),
    daily_limit: Number(dailyLimit) || 200,
    created_at: new Date().toISOString(),
    revoked_at: null,
    last_used_at: null,
    usage: { day: null, count: 0, total: 0 },
  };
  await writeRecord(record);
  return { key: secret, record: publicRecord(record) };
}

export function publicRecord(record) {
  return {
    id: record.id,
    label: record.label,
    prefix: record.prefix,
    created_at: record.created_at,
    revoked_at: record.revoked_at ?? null,
    last_used_at: record.last_used_at ?? null,
    usage_today: record.usage?.day === today() ? record.usage.count : 0,
    daily_limit: record.daily_limit,
    usage_total: record.usage?.total ?? 0,
  };
}

function today() {
  return new Date().toISOString().slice(0, 10);
}

/**
 * Verify a bearer credential and count the call against its daily quota.
 * Returns { ok, record } or { ok:false, status, error }.
 */
export async function authorize(authorizationHeader) {
  const header = String(authorizationHeader ?? '').trim();
  const match = /^Bearer\s+(.+)$/i.exec(header);
  if (!match) return { ok: false, status: 401, error: 'Missing Authorization: Bearer <api key> header.' };
  const secret = match[1].trim();
  if (!secret.startsWith('pari_sk_') || secret.length < 20) {
    return { ok: false, status: 401, error: 'That does not look like a PARI API key.' };
  }

  // The id is not encoded in the key, so scan the prefix to find candidates.
  // Blobs cannot be prefix-scanned cheaply, so ids are derived deterministically
  // from the credential instead: see createKey's index below.
  const id = `key_${createHash('sha256').update(`id:${secret}`).digest('hex').slice(0, 18)}`;
  const record = await readRecord(id);
  if (!record) return { ok: false, status: 401, error: 'Unknown API key.' };
  if (!safeEqual(record.hash, hashKey(secret, record.salt))) {
    return { ok: false, status: 401, error: 'Unknown API key.' };
  }
  if (record.revoked_at) return { ok: false, status: 401, error: 'This API key was revoked.' };

  const day = today();
  if (record.usage?.day !== day) record.usage = { day, count: 0, total: record.usage?.total ?? 0 };
  if (record.usage.count >= record.daily_limit) {
    return {
      ok: false,
      status: 429,
      error: `Daily quota of ${record.daily_limit} requests reached for this key.`,
    };
  }
  record.usage.count += 1;
  record.usage.total += 1;
  record.last_used_at = new Date().toISOString();
  await writeRecord(record);
  return { ok: true, record };
}

export async function revokeKey(authorizationHeader) {
  const result = await authorize(authorizationHeader);
  if (!result.ok) return result;
  result.record.revoked_at = new Date().toISOString();
  await writeRecord(result.record);
  return { ok: true, record: result.record };
}

export async function storeBackend() {
  return (await backend()).kind;
}
