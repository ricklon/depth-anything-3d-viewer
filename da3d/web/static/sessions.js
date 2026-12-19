// Measurement sessions kept in this browser. Details and contents are apart, so listing stays quick.
let database = null;

function settle(request, event = 'success') {
  return new Promise((resolve, reject) => {
    request[`on${event}`] = () => resolve(request.result);
    request.onerror = request.onabort = () => reject(request.error);
  });
}

async function begin(mode) {
  if (!database) {
    const request = indexedDB.open('da3d', 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('sessions', { keyPath: 'id' });
      request.result.createObjectStore('contents');
    };
    database = settle(request);
    database.catch(() => { database = null; });
  }
  return (await database).transaction(['sessions', 'contents'], mode);
}

/** Newest first: { id, name, changed, heights, scanned }. */
export async function listSessions() {
  const sessions = await settle((await begin('readonly')).objectStore('sessions').getAll());
  return sessions.sort((a, b) => b.changed - a.changed);
}

export async function readSession(id) {
  return settle((await begin('readonly')).objectStore('contents').get(id));
}

export async function writeSession(session, text) {
  const transaction = await begin('readwrite');
  transaction.objectStore('sessions').put(session);
  transaction.objectStore('contents').put(text, session.id);
  await settle(transaction, 'complete');
}

export async function removeSession(id) {
  const transaction = await begin('readwrite');
  transaction.objectStore('sessions').delete(id);
  transaction.objectStore('contents').delete(id);
  await settle(transaction, 'complete');
}
