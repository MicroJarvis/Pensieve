#!/usr/bin/perl
# Project-authored protocol fixture. No commands, modules or network.
use strict;
use warnings;
$| = 1;
my ($mode) = $0 =~ /fixture ([a-z-]+)$/ or die "fixture name";
my $leader = $$;
die "not a private group" unless getpgrp(0) == $leader;

sub tree {
    # Wait for both descendants before allowing the leader to exit.
    pipe(my $read, my $write) or die "pipe";
    my $child = fork() // die "fork";
    if (!$child) {
        close $read;
        if ($mode eq 'closed') {
            close STDOUT;
            close STDERR;
        }
        $SIG{TERM} = 'IGNORE';
        my $grandchild = fork() // die "fork";
        if (!$grandchild) {
            print $write "$$\n";
            close $write;
        }
        sleep 30;
        exit 50;
    }
    close $write;
    my $grandchild = <$read> // die "missing grandchild";
    print "tree=$leader $child $grandchild";
    exit 23 if $mode eq 'exit';
    exit 0 if $mode eq 'orphan' || $mode eq 'closed';
    sleep 30;
    exit 51;
}

print "leader=$leader\n" if @ARGV != 1;
if (@ARGV == 1 && $ARGV[0] eq '--version') {
    print STDERR "checking $leader\n";
    exit 17 if $mode eq 'bad-probe';
    exit 0 if $mode eq 'empty-probe';
    tree() if $mode eq 'slow-probe';
    open(my $marker, '>', 'marker') or die "probe cwd";
    print "fixture 1.0\n";
    exit 0;
}

die "arguments" unless @ARGV == 4 && $ARGV[0] eq '--input' && $ARGV[2] eq '--output';
my ($input, $output) = @ARGV[1, 3];
die "cwd" if -e 'marker' || $output !~ m{/pensieve job [^/]+/run/candidate output$};
die "input" unless $input =~ /input with spaces \$\(literal\)$/;
open(my $source, '<', $input) or die "input missing";
print STDERR "running\n";
exit 0 if $mode eq 'no-output';
if ($mode eq 'link') {
    symlink($input, $output) or die "link";
    exit 0;
}
open(my $out, '>', $output) or die "output";
print $out $_ while <$source>;
close $out or die "close";
die "wrong directory" unless -s 'candidate output';
print "output=$output\nprogress=35\r";
tree() unless $mode eq 'ok';
print STDERR 'x' x 150000, "\n";
print "progress=15\nprogress=120\nprogress=100\nprogress=80\nlast";
