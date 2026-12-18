// Officer login for the dashboard (server/officers.py). With $WTW_OFFICERS unset the server never answers
// 401 or 403 and this changes nothing. Otherwise the first refused call asks once for the officer's token,
// keeps it in this browser (localStorage) and repeats the call with  Authorization: Bearer <token>.
// A 403 (a viewer pressing an officer button) is shown, not retried. officerLogout() forgets the token.
(() => {
  const KEY = 'wtw-officer-token', plain = window.fetch.bind(window);
  let asking = null, declined = false;
  const withToken = init => {
    const t = localStorage.getItem(KEY);
    if (!t) return init;
    const headers = new Headers((init && init.headers) || {});
    headers.set('Authorization', 'Bearer ' + t);
    return { ...init, headers };
  };
  const askToken = () => asking || (asking = new Promise(done => {
    const t = declined ? null : prompt('Officer token (WTW_OFFICERS on the control-room server):');
    if (t && t.trim()) localStorage.setItem(KEY, t.trim()); else declined = true;  // reload the page to try again
    asking = null;
    done(Boolean(t && t.trim()));
  }));
  window.fetch = async (url, init) => {
    let r = await plain(url, withToken(init));
    if (r.status === 401) {
      localStorage.removeItem(KEY);  // missing or no longer valid
      if (await askToken()) r = await plain(url, withToken(init));
    }
    if (r.status === 403) {
      const d = await r.clone().json().catch(() => ({}));
      alert(d.detail || 'This login may not do that.');
    }
    return r;
  };
  window.officerLogout = () => localStorage.removeItem(KEY);
})();
