require 'json'
require 'rexml/document'

root = ARGV.fetch(0)
release_sha, release_path = File.read(File.join(root, 'final.binary.sha256')).split(/\s+/, 2)
trace_sha = File.read(File.join(root, 'metal-4.binary.sha256')).split.first
raise 'Metal trace was recorded with a different binary' unless release_sha == trace_sha

binary = File.basename(release_path.strip)
target = ->(process) { process.to_s.start_with?("#{binary} (") }
label_pattern = /spirula:c00:(\d+):(\d+):([a-zA-Z0-9_-]+)/

def rows(root, table)
  values = {}
  File.foreach(File.join(root, "#{table}.xml")) do |line|
    xml = line[/<row>.*<\/row>/]
    next unless xml

    row = REXML::Document.new(xml).root
    row.each_recursive do |element|
      id = element.attributes['id']
      values[id] = element.text || element.attributes['fmt'] if id
    end
    yield row.elements.to_a.map { |element| values[element.attributes['ref']] || element.text || element.attributes['fmt'] }
  end
end

def union_length(intervals, from, to)
  cursor = from
  total = 0
  intervals.sort.each do |start, finish|
    next if finish <= from || start >= to

    cursor = [start, cursor].max
    stop = [finish, to].min
    next if stop <= cursor

    total += stop - cursor
    cursor = stop
  end
  total
end

def idle_length(intervals, from, to)
  return 0 if from >= to

  index = intervals.bsearch_index { |_, finish| finish > from }
  return 0 unless index

  total = 0
  while index < intervals.size
    start, finish = intervals[index]
    break if start >= to

    total += [finish, to].min - [start, from].max
    index += 1
  end
  total
end

captures = Hash.new { |hash, step| hash[step] = [] }
totals = {}
finished = false
File.foreach(File.join(root, 'metal-4.jsonl')) do |line|
  if line.start_with?('gpu-stage-detail step=') && line.include?(' stages=')
    fields = line.split.drop(1).map { |entry| entry.split('=', 2) }.to_h
    captures[Integer(fields.fetch('step'))] << fields
  elsif (event_json = line[/\{"event":"StepCommitted".*\}/])
    event = JSON.parse(event_json)
    totals[event.fetch('step_index')] = event.fetch('gpu_work')
  elsif (event_json = line[/\{"event":"Finished".*\}/])
    finished = JSON.parse(event_json).fetch('steps_committed') == 4
  end
end
raise 'Trace did not cover four committed captures' unless finished && totals.keys == [1, 2, 3, 4] && captures.keys == totals.keys

resolve_windows = []
command_tags = {}
command_groups = Hash.new { |hash, key| hash[key] = [] }
rows(root, 'metal-application-command-buffer-submissions') do |row|
  next unless target.call(row[7])

  start = Integer(row[0])
  finish = start + Integer(row[1])
  label = row[10].to_s
  if (match = label.match(label_pattern))
    capture, ordinal, stage = match.captures
    command_tags[row[14]] = [capture, ordinal, stage]
    command_groups[[capture, ordinal]] << [start, finish, row[14], stage]
  elsif label.include?('spirula:gpu:timing:encoder')
    if resolve_windows.last && resolve_windows.last[1] >= start
      resolve_windows.last[1] = [finish, resolve_windows.last[1]].max
    else
      resolve_windows << [start, finish]
    end
  end
end
raise 'Missing query resolve windows' unless resolve_windows.size == captures.size

activity = []
tagged_activity = Hash.new { |hash, key| hash[key] = [] }
rows(root, 'metal-gpu-intervals') do |row|
  next unless target.call(row[10])

  start = Integer(row[0])
  finish = start + Integer(row[1])
  activity << [start, finish]
  match = row[6].to_s.match(label_pattern)
  tag = match ? match.captures : command_tags[row[15]]
  if tag
    capture, ordinal, stage = tag
    tagged_activity[[capture, ordinal]] << [start, finish, stage, row[15]]
  end
end
raise 'Target process has no GPU activity' if activity.empty?

idle = []
rows(root, 'metal-gpu-state-intervals') do |row|
  next unless row[2] == 'Idle'

  start = Integer(row[0])
  idle << [start, start + Integer(row[1])]
end
raise 'Device trace has no Idle intervals' if idle.empty?
idle.sort!

counters = %w[upload_bytes readback_bytes submissions waits readback_maps]
windows = []
File.open(File.join(root, 'metal-stage-activity.tsv'), 'w') do |stage_out|
  File.open(File.join(root, 'metal-commands.tsv'), 'w') do |command_out|
    File.open(File.join(root, 'metal-submissions.tsv'), 'w') do |submission_out|
      stage_out.puts %w[step submission stage start_ns end_ns device_idle_before_ns command_buffer_id].join("\t")
      command_out.puts %w[step submission commit_ns complete_ns command_buffer_id label].join("\t")
      submission_out.puts ( %w[step submission stages window_start_ns window_end_ns process_gpu_busy_ns device_idle_ns metal_labeled_buffers] + counters ).join("\t")
      puts %w[step window_ns process_gpu_busy_ns device_idle_ns metal_labeled_buffers rust_submissions].join("\t")
      captures.each do |step, records|
        counters.each do |counter|
          raise "Step #{step} #{counter} mismatch" unless records.sum { |record| Integer(record.fetch(counter)) } == totals.fetch(step).fetch(counter)
        end
        groups = records.map { |record| command_groups.fetch(record.values_at('capture', 'submit')).sort }
        finish = resolve_windows[step - 1].first
        from = step == 1 ? groups.first.first.first : resolve_windows[step - 2].last
        windows << [step, from, finish]
        records.each_with_index do |record, index|
          key = record.values_at('capture', 'submit')
          start = index.zero? ? from : groups[index].first.first
          stop = index == records.size - 1 ? finish : groups[index + 1].first.first
          raise "Overlapping host submission boundaries in step #{step}" unless start < stop

          active = union_length(activity, start, stop)
          elapsed_idle = union_length(idle, start, stop)
          ordinal = Integer(record.fetch('submit'))
          submission_out.puts ([step, ordinal, record.fetch('stages'), start, stop, active, elapsed_idle, groups[index].size] +
            record.values_at(*counters)).join("\t")
          groups[index].each { |command| command_out.puts [step, ordinal, *command].join("\t") }
          tagged = tagged_activity.fetch(key).uniq.sort
          expected_stages = record.fetch('stages').split(',') - ['none']
          missing_stages = expected_stages - tagged.map { |entry| entry[2] }
          raise "Missing Metal stage labels in step #{step}, submit #{ordinal}: #{missing_stages.join(', ')}" unless missing_stages.empty?

          prior = start
          tagged.each do |begin_ns, end_ns, stage, buffer|
            gap = idle_length(idle, prior, begin_ns)
            stage_out.puts [step, ordinal, stage, begin_ns, end_ns, gap, buffer].join("\t")
            prior = [prior, end_ns].max
          end
        end
        puts [step, finish - from, union_length(activity, from, finish), union_length(idle, from, finish),
              groups.sum(&:size), records.size].join("\t")
      end
    end
  end
end

File.open(File.join(root, 'metal-resource-lifetimes.tsv'), 'w') do |out|
  out.puts %w[step resource_id label size_bytes allocation_ns deallocation_ns lifetime_ns].join("\t")
  rows(root, 'metal-resource-allocations') do |row|
    next unless target.call(row[2]) && row[13] == 'Deallocation' && row[1]

    time = Integer(row[0])
    age = Integer(row[1])
    step = windows.find { |_, from, to| time >= from && time < to }&.first
    next unless step

    out.puts [step, row[4], row[6], row[9], time - age, time, age].join("\t")
  end
end
