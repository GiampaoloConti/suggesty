// Service worker for the morning notification. It shows the notification the
// `morning-push` server function sends and opens the app when it is tapped.
// It caches nothing, so the app is always loaded from the network.
//
// The message is JSON in the Declarative Web Push format:
// { web_push: 8030, notification: { title, body, navigate } }
// Safari on iOS 18.4 and later shows such a message by itself. Other browsers
// hand it to this worker.

const scope = self.registration.scope;

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('push', (event) => {
  let notification = {};
  try {
    notification = event.data?.json()?.notification ?? {};
  } catch {
    // A message that is not JSON is shown with the default text.
  }
  const italian = (self.navigator.language || '').toLowerCase().startsWith('it');
  // Every push has to show a notification, or the browser withdraws the permission.
  event.waitUntil(
    self.registration.showNotification(notification.title || 'Suggesty', {
      body: notification.body || (italian ? "L'outfit di oggi è pronto." : "Today's outfit is ready."),
      icon: new URL('icon-192.png', scope).href,
      // A new notification replaces the one from the day before.
      tag: 'morning',
      data: { url: notification.navigate || scope },
    }),
  );
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const url = event.notification.data?.url || scope;
  event.waitUntil(
    (async () => {
      const windows = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
      const open = windows.find((client) => client.url.startsWith(scope));
      if (open != null) {
        await open.focus();
        return;
      }
      await self.clients.openWindow(url);
    })(),
  );
});

// The browser can replace a subscription at any time. The new one is saved to
// the database by the app the next time it opens (`syncMorning`).
self.addEventListener('pushsubscriptionchange', (event) => {
  const options = event.oldSubscription?.options;
  if (options?.applicationServerKey != null) {
    event.waitUntil(
      self.registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: options.applicationServerKey,
      }),
    );
  }
});
