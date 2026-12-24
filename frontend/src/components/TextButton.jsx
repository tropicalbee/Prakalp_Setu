import { cn } from 'cn';
import { Button } from '@/components/ui/button';

export default function TextButton({ className, ...props }) {
  return (
    <Button
      variant="link"
      className={cn('h-auto min-h-10 min-w-10 justify-start border-0 px-0 text-left font-normal whitespace-normal text-muted-foreground focus-visible:underline aria-expanded:text-foreground', className)}
      {...props}
    />
  );
}
