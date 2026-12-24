import { Component } from 'react';
import { stringsFor } from '../i18n.js';
import { readSavedSession } from '../session.js';
import TextButton from './TextButton.jsx';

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
      <div role="alert" className="flex h-dvh flex-col items-center justify-center gap-2 p-6 text-center">
        <p>{t.crashed}</p>
        <TextButton onClick={() => window.location.reload()} className="font-medium text-foreground underline">
          {t.reload}
        </TextButton>
      </div>
    );
  }
}
