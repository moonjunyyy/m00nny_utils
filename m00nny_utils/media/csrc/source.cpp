#include "source.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>

extern "C" {
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/display.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
}

/*
The program ffmpeg does a number of things around the libraries, and these are done here the same way, so that a file gives
the numbers the program gives: pictures are turned as the file says, a part begins at the frame of its first moment and not
at the key frame before it, and video comes at the constant rate of its stream (a late frame repeats the one before it).
*/
namespace m00nny::media {

int check(int code, const std::string& what)
{
    if (code >= 0) return code;
    char text[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, text, sizeof text);
    if (code == AVERROR(ENOENT)) throw Missing(what + ": " + text);
    throw Error(what + ": " + text);
}

template <typename T>
static T* made(T* p) { if (!p) throw std::bad_alloc(); return p; }

Frame new_frame() { return Frame(made(av_frame_alloc())); }

// ---- turning --------------------------------------------------------------------------------------------------------

static const std::int32_t* matrix_of(const AVStream* stream)
{
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 102)
    const AVPacketSideData* side = av_packet_side_data_get(stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                                                           AV_PKT_DATA_DISPLAYMATRIX);
    return side ? reinterpret_cast<const std::int32_t*>(side->data) : nullptr;
#else
    return reinterpret_cast<const std::int32_t*>(av_stream_get_side_data(stream, AV_PKT_DATA_DISPLAYMATRIX, nullptr));
#endif
}

static const std::int32_t* matrix_of(const AVFrame* frame)
{
    const AVFrameSideData* side = av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
    return side ? reinterpret_cast<const std::int32_t*>(side->data) : nullptr;
}

static double turn_of(const std::int32_t* matrix)            // degrees, in [0, 360)
{
    if (!matrix) return 0;
    double turn = -std::round(av_display_rotation_get(matrix));
    if (std::isnan(turn)) return 0;
    return turn - 360 * std::floor(turn / 360 + 0.9 / 360);
}

static bool on_its_side(const std::int32_t* matrix)
{
    const double turn = turn_of(matrix);
    return std::abs(turn - 90) < 1 || std::abs(turn - 270) < 1;
}

static std::string upright(const std::int32_t* matrix)       // the filters that turn it, each with a comma after it
{
    if (!matrix) return "";
    const double turn = turn_of(matrix);
    if (std::abs(turn - 90) < 1)  return matrix[3] > 0 ? "transpose=cclock_flip," : "transpose=clock,";
    if (std::abs(turn - 270) < 1) return matrix[3] < 0 ? "transpose=clock_flip," : "transpose=cclock,";
    if (std::abs(turn - 180) < 1) return std::string(matrix[0] < 0 ? "hflip," : "") + (matrix[4] < 0 ? "vflip," : "");
    if (std::abs(turn) > 1)       return "rotate=" + std::to_string(turn) + "*PI/180,";
    return matrix[4] < 0 ? "vflip," : "";
}

// ---- what comes out ------------------------------------------------------------------------------------------------

/* Frames to a constant rate, as the program ffmpeg does it for an output that keeps no times. */
struct Steady
{
    double next = 0;                                        // the place of the next frame that goes out
    std::int64_t before[3] = {0, 0, 0};
    bool first = true;

    /* How often the last frame goes out again, and then how often this one. */
    std::pair<std::int64_t, std::int64_t> place(double at, double length)
    {
        double early = at - next, end = early + length;
        std::int64_t last = 0, now = 1;
        if (early < 0 && end > 0) early = 0;
        if (first && early >= 0.5) end = length, early = 0, next = std::rint(at);   // it begins there: nothing to fill
        first = false;
        if (end < -1.1) now = 0;
        else if (end > 1.1)
        {
            now = std::llrint(end);
            if (early > 1.1) last = std::llrint(early - 0.6);
        }
        now = std::max<std::int64_t>(now, 0);
        last = std::min(last, now);
        before[2] = before[1], before[1] = before[0], before[0] = last;
        next += static_cast<double>(now);
        return {last, now - last};
    }

    std::int64_t finish() const                             // the last frame again, for a stream that ends late
    {
        return std::max(std::min(before[0], before[1]), std::min(std::max(before[0], before[1]), before[2]));
    }
};

/* What the graph of filters begins with and what it ends in, beside the filters asked for. */
struct Ends
{
    std::string before, after;
    AVRational time_base = {1, 25}, rate = {0, 1};
    int threads = 1;
};

/* Frames in at one end, the bytes of `Decoded` out at the other. */
class Pipe
{
public:
    Pipe(const AVFrame* like, const Ends& ends, const std::string& graph, bool still)
        : still(still), video(like->width > 0), last(new_frame()), now(new_frame())
    {
        chain.reset(made(avfilter_graph_alloc()));
        chain->nb_threads = ends.threads;
        check(av_opt_set(chain.get(), "scale_sws_opts", "flags=bicubic", 0), "filters");    // as the program ffmpeg asks for
        source = made(avfilter_graph_alloc_filter(chain.get(), avfilter_get_by_name(video ? "buffer" : "abuffer"), "source"));
        describe(like, ends);
        check(avfilter_init_str(source, nullptr), "filters");
        check(avfilter_graph_create_filter(&sink, avfilter_get_by_name(video ? "buffersink" : "abuffersink"), "sink", nullptr, nullptr,
                                           chain.get()), "filters");
        const std::string whole = "[source]" + ends.before +
            (graph.empty() ? "" : std::string(video ? "null" : "anull") + "[in];" + graph + ";[out]") + ends.after + "[sink]";
        connect(whole);
        check(avfilter_graph_config(chain.get(), nullptr), "filters '" + whole + "'");
        rate = video ? av_buffersink_get_frame_rate(sink) : AVRational{0, 1};
        if (video && (rate.num <= 0 || rate.den <= 0)) rate = ends.rate.num > 0 ? ends.rate : AVRational{25, 1};
    }

    /* A frame (it is taken), or nullptr after the last. False: no more is wanted. */
    bool push(AVFrame* frame)
    {
        const int sent = av_buffersrc_add_frame_flags(source, frame, 0);
        if (sent != AVERROR_EOF) check(sent, "filters");
        while (!ended)
        {
            const int got = av_buffersink_get_frame(sink, now.get());
            if (got == AVERROR(EAGAIN)) break;
            if (got == AVERROR_EOF) { finish(); break; }
            check(got, "filters");
            if (video) picture(); else sound();
            av_frame_unref(now.get());
        }
        return !ended && sent != AVERROR_EOF;
    }

    Decoded out;

private:
    bool still, video, ended = false;
    Graph chain;
    AVFilterContext *source = nullptr, *sink = nullptr;
    AVRational rate;
    Steady steady;
    Frame last, now;

    void describe(const AVFrame* like, const Ends& ends)
    {
        std::unique_ptr<AVBufferSrcParameters, void (*)(void*)> par(made(av_buffersrc_parameters_alloc()), av_free);
        par->format = like->format;
        par->time_base = ends.time_base;
        if (video)
        {
            par->width = like->width, par->height = like->height;
            par->sample_aspect_ratio = like->sample_aspect_ratio;
            par->frame_rate = ends.rate;
#if LIBAVFILTER_VERSION_MAJOR >= 10
            par->color_space = like->colorspace, par->color_range = like->color_range;
#endif
#if LIBAVFILTER_VERSION_MAJOR >= 12
            par->alpha_mode = like->alpha_mode;
#endif
        }
        else
        {
            par->sample_rate = like->sample_rate;
            par->ch_layout = like->ch_layout;               // lent: it is copied by the next line
        }
        check(av_buffersrc_parameters_set(source, par.get()), "filters");
    }

    void connect(const std::string& whole)
    {
        AVFilterInOut *from = avfilter_inout_alloc(), *to = avfilter_inout_alloc();
        if (from && to)
        {
            from->name = av_strdup("source"), from->filter_ctx = source;
            to->name = av_strdup("sink"), to->filter_ctx = sink;
        }
        const int parsed = from && to ? avfilter_graph_parse_ptr(chain.get(), whole.c_str(), &to, &from, nullptr) : AVERROR(ENOMEM);
        avfilter_inout_free(&from), avfilter_inout_free(&to);
        check(parsed, "filters '" + whole + "'");
    }

    void picture()
    {
        if (still) { write(now.get(), 1); ended = true; return; }
        const double ticks = av_q2d(av_buffersink_get_time_base(sink)) * av_q2d(rate);
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 30, 100)
        const std::int64_t length = now->duration;
#else
        const std::int64_t length = now->pkt_duration;
#endif
        double at = now->pts == AV_NOPTS_VALUE ? steady.next : static_cast<double>(now->pts) * ticks;
        at += (at > 0 ? 1.0 : at < 0 ? -1.0 : 0.0) / (1 << 17);     // not on the middle between two places
        const auto [again, once] = steady.place(at, length > 0 ? static_cast<double>(length) * ticks : 1.0);
        write(last->data[0] ? last.get() : now.get(), again);
        write(now.get(), once);
        std::swap(last, now);
    }

    void finish()
    {
        if (video && !still && last->data[0]) write(last.get(), steady.finish());
        ended = true;
    }

    void write(const AVFrame* frame, std::int64_t times)
    {
        if (times <= 0) return;
        if (!out.count) out.width = frame->width, out.height = frame->height, out.channels = 3;
        else if (out.width != frame->width || out.height != frame->height) throw Error("the pictures of the stream change their size");
        const std::size_t row = 3 * static_cast<std::size_t>(frame->width), size = row * static_cast<std::size_t>(frame->height);
        for (; times > 0; times--, out.count++)
        {
            const std::size_t at = out.data.size();
            out.data.resize(at + size);
            for (int y = 0; y < frame->height; y++)
                std::memcpy(&out.data[at + static_cast<std::size_t>(y) * row], frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0], row);
        }
    }

    void sound()
    {
        out.channels = now->ch_layout.nb_channels;
        const std::size_t size = 2 * static_cast<std::size_t>(now->nb_samples) * static_cast<std::size_t>(out.channels);
        out.data.insert(out.data.end(), now->data[0], now->data[0] + size);
        out.count += now->nb_samples;
    }
};

// ---- a file --------------------------------------------------------------------------------------------------------

Source::Source(const std::string& given, AVMediaType kind, bool still) : path(given), kind(kind)
{
    AVFormatContext* opened = nullptr;
    AVDictionary* options = nullptr;
    av_dict_set(&options, "pattern_type", "none", 0);       // a % in the name of a picture is a %
    // a name with a colon in it is a file all the same; an address (scheme://) is left as it is
    const std::string name = given.find("://") == std::string::npos ? "file:" + given : given;
    const int code = avformat_open_input(&opened, name.c_str(), nullptr, &options);
    av_dict_free(&options);
    check(code, given);
    format.reset(opened);
    // a still picture is decoded whole anyway (peek), and that says all there is to know
    if (!still || !format->nb_streams) check(avformat_find_stream_info(format.get(), nullptr), given);

    for (unsigned i = 0; i < format->nb_streams; i++)
    {
        AVStream* stream = format->streams[i];
        const AVCodecParameters* par = stream->codecpar;
        stream->discard = AVDISCARD_ALL;
        if (par->codec_type != kind) continue;
        Stream one;
        one.index = static_cast<int>(i);
        one.codec = avcodec_get_name(par->codec_id);
        one.width = par->width, one.height = par->height;
        if (on_its_side(matrix_of(stream))) std::swap(one.width, one.height);
        one.rate = stream->r_frame_rate;
        one.channels = par->ch_layout.nb_channels, one.sample_rate = par->sample_rate;
        if (stream->duration != AV_NOPTS_VALUE) one.duration = static_cast<double>(stream->duration) * av_q2d(stream->time_base);
        else if (format->duration != AV_NOPTS_VALUE) one.duration = static_cast<double>(format->duration) / AV_TIME_BASE;
        one.frames = stream->nb_frames;
        for (const AVDictionaryEntry* tag = nullptr; (tag = av_dict_get(stream->metadata, "", tag, AV_DICT_IGNORE_SUFFIX));)
            one.tags[tag->key] = tag->value;
        found.push_back(std::move(one));
    }
}

Decoder Source::open(int stream, bool still)
{
    AVStream* s = format->streams[found.at(static_cast<std::size_t>(stream)).index];
    const AVCodec* codec = avcodec_find_decoder(s->codecpar->codec_id);
    if (!codec) throw Error(path + ": this FFmpeg has no decoder for " + avcodec_get_name(s->codecpar->codec_id));
    Decoder decoder(made(avcodec_alloc_context3(codec)));
    check(avcodec_parameters_to_context(decoder.get(), s->codecpar), path);
    decoder->pkt_timebase = s->time_base;
    decoder->thread_count = still || kind != AVMEDIA_TYPE_VIDEO ? 1 : 0;    // pictures are many, each its own work
    check(avcodec_open2(decoder.get(), codec, nullptr), path);
    s->discard = AVDISCARD_DEFAULT;
    return decoder;
}

bool Source::next(AVCodecContext* decoder, int stream, AVFrame* frame)
{
    const int index = found[static_cast<std::size_t>(stream)].index;
    Packet packet(made(av_packet_alloc()));
    for (;;)
    {
        const int got = avcodec_receive_frame(decoder, frame);
        if (got >= 0) return true;
        if (got == AVERROR_EOF) return false;
        if (got != AVERROR(EAGAIN)) check(got, path);
        if (drained) return false;
        int read;
        while ((read = av_read_frame(format.get(), packet.get())) >= 0 && packet->stream_index != index) av_packet_unref(packet.get());
        if (read < 0)
        {
            if (read != AVERROR_EOF) check(read, path);
            drained = true;
            check(avcodec_send_packet(decoder, nullptr), path);
            continue;
        }
        const std::int64_t move = av_rescale_q(offset, AVRational{1, AV_TIME_BASE}, format->streams[index]->time_base);
        if (packet->pts != AV_NOPTS_VALUE) packet->pts += move;
        if (packet->dts != AV_NOPTS_VALUE) packet->dts += move;
        const int sent = avcodec_send_packet(decoder, packet.get());
        // a damaged packet is left out, as the program does; that nothing at all came is said at the end
        if (sent < 0 && sent != AVERROR_INVALIDDATA) check(sent, path);
        av_packet_unref(packet.get());
    }
}

void Source::peek(int stream)
{
    Decoder decoder = open(stream, true);
    first = new_frame();
    if (!next(decoder.get(), stream, first.get())) throw Error(path + ": there is no picture in it");
    first_of = stream;
    const AVStream* s = format->streams[found[static_cast<std::size_t>(stream)].index];
    const std::int32_t* matrix = matrix_of(first.get());
    if (!matrix) matrix = matrix_of(s);
    Stream& one = found[static_cast<std::size_t>(stream)];
    one.width = first->width, one.height = first->height;
    if (on_its_side(matrix)) std::swap(one.width, one.height);
}

Decoded Source::decode(int stream, double start, double length, const std::string& graph, bool still, int channels, int sample_rate)
{
    if (still && first_of != stream) peek(stream);
    AVStream* s = format->streams[found.at(static_cast<std::size_t>(stream)).index];
    const bool video = kind == AVMEDIA_TYPE_VIDEO;
    const AVRational sound_base = {1, std::max(1, s->codecpar->sample_rate)};

    Ends ends;
    ends.time_base = video ? s->time_base : sound_base;
    ends.threads = still ? 1 : 0;
    if (video)
    {
        ends.rate = av_guess_frame_rate(format.get(), s, nullptr);
        ends.after = "format=pix_fmts=rgb24";
    }
    else
    {
        AVChannelLayout layout = {};
        char name[256] = {};
        av_channel_layout_default(&layout, channels > 0 ? channels : s->codecpar->ch_layout.nb_channels);
        const int described = av_channel_layout_describe(&layout, name, sizeof name);
        av_channel_layout_uninit(&layout);
        check(described, "channels");
        ends.after = "aformat=sample_fmts=s16:sample_rates=" + std::to_string(sample_rate > 0 ? sample_rate : s->codecpar->sample_rate)
                   + ":channel_layouts=" + name;
    }
    if (still)
    {
        const std::int32_t* matrix = matrix_of(first.get());
        ends.before = upright(matrix ? matrix : matrix_of(s));
        first->pts = 0;
        Pipe pipe(first.get(), ends, graph, true);
        first_of = -1;                                      // it is taken
        if (pipe.push(first.get())) pipe.push(nullptr);
        if (!pipe.out.count) throw Error(path + ": the filters let no picture through");
        return std::move(pipe.out);
    }

    Decoder decoder = open(stream, false);                  // before seeking, which goes by the streams that are read
    // to the key frame before the start; the filters then leave out what comes before the first moment
    std::int64_t from = std::llrint(start * AV_TIME_BASE);
    if (format->start_time != AV_NOPTS_VALUE) from += format->start_time;
    offset = -from;
    if (start > 0)
    {
        std::int64_t seek = from;
        if (!(format->iformat->flags & AVFMT_SEEK_TO_PTS) && video && s->codecpar->video_delay) seek -= 3 * AV_TIME_BASE / 23;
        avformat_seek_file(format.get(), -1, INT64_MIN, seek, seek, 0);     // where it cannot, it reads from the beginning
    }
    char part[96];
    std::snprintf(part, sizeof part, length >= 0 ? "%s=start=0:duration=%lldus," : "%s=start=0,", video ? "trim" : "atrim",
                  static_cast<long long>(std::llrint(length * AV_TIME_BASE)));

    Frame frame = new_frame();
    std::unique_ptr<Pipe> pipe;
    std::int64_t after = 0, rescaled = AV_NOPTS_VALUE;      // where the next frame begins when it does not say
    while (next(decoder.get(), stream, frame.get()))
    {
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 30, 100)
        const std::int64_t length_of = frame->duration;
#else
        const std::int64_t length_of = frame->pkt_duration;
#endif
        if (video)
        {
            frame->pts = frame->best_effort_timestamp != AV_NOPTS_VALUE ? frame->best_effort_timestamp : after;
            const std::int64_t usual = ends.rate.num > 0 ? av_rescale_q(1, av_inv_q(ends.rate), ends.time_base) : 1;
            after = frame->pts + (length_of > 0 ? length_of : usual);
        }
        else
        {
            if (frame->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC)      // a file that only says how many: the usual ones
                av_channel_layout_default(&frame->ch_layout, frame->ch_layout.nb_channels);
            const std::int64_t pts = frame->pts != AV_NOPTS_VALUE ? frame->pts : av_rescale_q(after, sound_base, s->time_base);
            frame->pts = av_rescale_delta(s->time_base, pts, sound_base, frame->nb_samples, &rescaled, sound_base);
            after = frame->pts + frame->nb_samples;
        }
        if (!pipe)
        {
            if (video)
            {
                const std::int32_t* matrix = matrix_of(frame.get());
                ends.before = upright(matrix ? matrix : matrix_of(s));
            }
            ends.before += part;
            pipe = std::make_unique<Pipe>(frame.get(), ends, graph, false);
        }
        if (!pipe->push(frame.get())) return std::move(pipe->out);
    }
    if (!pipe) throw Error(path + ": nothing could be decoded from " + std::to_string(start) + " s on");
    pipe->push(nullptr);
    return std::move(pipe->out);
}

// ---- a picture in memory -------------------------------------------------------------------------------------------

Decoded filter_picture(const std::uint8_t* pixels, int width, int height, int channels, const std::string& graph)
{
    const std::size_t all = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (graph.empty())                                      // nothing to do but to give it its three channels
    {
        Decoded out;
        out.count = 1, out.width = width, out.height = height, out.channels = 3;
        if (channels == 3) out.data.assign(pixels, pixels + 3 * all);
        else
        {
            out.data.resize(3 * all);
            for (std::size_t i = 0; i < all; i++) out.data[3 * i] = out.data[3 * i + 1] = out.data[3 * i + 2] = pixels[i];
        }
        return out;
    }
    Frame frame = new_frame();
    frame->width = width, frame->height = height;
    frame->format = channels == 3 ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_GRAY8;
    frame->sample_aspect_ratio = AVRational{0, 1};
    check(av_frame_get_buffer(frame.get(), 0), "picture");
    const std::size_t row = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    for (int y = 0; y < height; y++)
        std::memcpy(frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0], pixels + static_cast<std::size_t>(y) * row, row);
    frame->pts = 0;
    Ends ends;
    ends.after = "format=pix_fmts=rgb24";
    ends.rate = {25, 1};
    Pipe pipe(frame.get(), ends, graph, true);
    if (pipe.push(frame.get())) pipe.push(nullptr);
    if (!pipe.out.count) throw Error("the filters let no picture through");
    return std::move(pipe.out);
}

} // namespace m00nny::media
