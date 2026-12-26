#!/usr/bin/perl
# Project-authored protocol fixture. No commands, modules or network.
use strict;
use warnings;
$| = 1;
my ($mode) = $0 =~ /fixture ([a-z-]+)$/ or die "fixture name";
my $leader = $$;
die "not a private group" unless getpgrp(0) == $leader;

# Unit tests only. A single synthetic track with a known nonzero residual.
if ($mode =~ /^sparse-(.+)$/) {
    my $case = $1;
    if (@ARGV == 1 && $ARGV[0] eq '-h') {
        my $version = $case eq 'version' ? '4.2.01' : '4.2.0';
        print "COLMAP $version (Commit Unknown on Unknown without GPU support)\n";
        exit 0;
    }
    my $stage = shift;
    my %args = @ARGV;
    my $db = $args{'--database_path'} // die "database";
    sub write_table {
        my ($path, $bytes) = @_;
        open(my $f, '>', $path) or die "open";
        print $f $bytes;
        close $f or die "write";
    }
    if ($stage eq 'feature_extractor') {
        die "extract" unless -d $args{'--image_path'} && !-e $db &&
            $args{'--ImageReader.camera_params'} eq '720,720,400,300' &&
            $args{'--FeatureExtraction.use_gpu'} eq '0';
        exit 13 if $case eq 'extract';
        write_table($db, 'features') unless $case eq 'no-db';
        exit 0;
    }
    die "missing database" unless -s $db;
    if ($stage eq 'exhaustive_matcher') {
        die "match" unless $args{'--FeatureMatching.use_gpu'} eq '0';
        exit 14 if $case eq 'match';
        write_table($db, 'matches');
        exit 0;
    }
    die "map" unless $stage eq 'mapper' && -d $args{'--image_path'} && -s $db == 7;
    exit 15 if $case eq 'map';
    exit 0 if $case eq 'no-model';
    my $dir = $args{'--output_path'} . '/0';
    mkdir $dir or die "mkdir";
    mkdir $args{'--output_path'} . '/1' if $case eq 'multiple';
    write_table("$dir/cameras.bin", pack('Q<L<l<Q<Q<d<4',1,5,1,800,600,720,720,400,300));
    my $images = pack('Q<',8);
    my $track = '';
    my $err = $case eq 'quality' ? 2 : 0.25;
    for my $i (0..7) {
        my $id = 42-$i;
        my $name = $case eq 'mapping' && !$i ? 'extra.png' : "view 0$i.png";
        $images .= pack('L<d<7L<Z*', $id,1,0,0,0,-$i,0,0,5,$name);
        if ($case eq 'empty' || ($case eq 'orphan' && !$i)) {
            $images .= pack('Q<',0);
        } else {
            $images .= pack('Q<d<2Q<',1,400-10*$i,300+$err,11);
            $track .= pack('L<L<',$id,0);
        }
    }
    write_table("$dir/images.bin",$images);
    my $points = $case eq 'empty' ? pack('Q<',0) :
        pack('Q<Q<d<3C3d<Q<',1,11,0,0,$case eq 'behind' ? -72 : 72,
             1,2,3,$case eq 'reported' ? 0 : $err,length($track)/8) . $track;
    write_table("$dir/points3D.bin",$points) unless $case eq 'missing';
    exit 0;
}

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
