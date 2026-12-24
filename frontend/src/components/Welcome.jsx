import { Button } from '@/components/ui/button';

export const WelcomeHeading = ({ t }) => (
  <h1 className="mb-3 text-xl font-medium text-balance">{t.welcome}</h1>
);

export const Examples = ({ t, disabled, onSelect }) => (
  <ul className="divide-y border-y">
    {t.examples.map((example) => (
      <li key={example}>
        <Button
          variant="ghost"
          onClick={() => onSelect(example)}
          disabled={disabled}
          className="h-auto min-h-12 w-full justify-start rounded-none border-0 px-0 py-2 text-left font-normal whitespace-normal text-muted-foreground transition-colors hover:bg-transparent hover:text-foreground"
        >
          {example}
        </Button>
      </li>
    ))}
  </ul>
);
