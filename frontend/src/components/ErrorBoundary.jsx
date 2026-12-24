import { Component } from 'react';
import { stringsFor } from '../i18n.js';
import { readSavedSession } from '../session.js';

// Language state may be what failed, so the locale comes from storage.
const savedStrings = () => {
  try {
    return stringsFor(readSavedSession(window.sessionStorage, window.localStorage)?.locale);
  } catch {
    return stringsFor('en-IN');
  }
};

export default class ErrorBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    const t = savedStrings();
    return (
      <div role="alert" className="flex h-dvh flex-col items-center justify-center gap-4 p-6 text-center text-gray-800">
        <p>{t.crashed}</p>
        <button
          type="button"
          onClick={() => window.location.reload()}
          className="rounded-full border border-gray-300 px-4 py-2 text-sm font-medium hover:bg-gray-50"
        >
          {t.reload}
        </button>
      </div>
    );
  }
}
