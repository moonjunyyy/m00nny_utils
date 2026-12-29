#ifndef LIBM00NNY_MEDIA_SOURCE_H
#define LIBM00NNY_MEDIA_SOURCE_H

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavformat/avformat.h>
}

namespace m00nny::media {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
struct Missing : Error { using Error::Error; };             // no such file

/* An FFmpeg object, freed as FFmpeg wants it (its free functions take the address of the pointer). */
template <typename T, void (*Free)(T**)>
struct Freed { void operator()(T* p) const { Free(&p); } };
using Format  = std::unique_ptr<AVFormatContext, Freed<AVFormatContext, avformat_close_input>>;
using Decoder = std::unique_ptr<AVCodecContext, Freed<AVCodecContext, avcodec_free_context>>;
using Graph   = std::unique_ptr<AVFilterGraph, Freed<AVFilterGraph, avfilter_graph_free>>;
using Frame   = std::unique_ptr<AVFrame, Freed<AVFrame, av_frame_free>>;
using Packet  = std::unique_ptr<AVPacket, Freed<AVPacket, av_packet_free>>;

int check(int code, const std::string& what);               // throws when code says so
Frame new_frame();

/* What a file says of one of its streams. */
struct Stream
{
    int index = 0;                                          // among all the streams of the file
    std::string codec;
    int width = 0, height = 0;                              // as it is shown: turned when the file says so
    AVRational rate = {0, 1};                               // of the frames
    int channels = 0, sample_rate = 0;
    double duration = -1;                                   // seconds; less than 0: unknown
    std::int64_t frames = 0;                                // 0: the file does not say
    std::map<std::string, std::string> tags;
};

/* What came out: pictures (count, height, width, 3) of 8 bits, or sound (count, channels) of 16 bits. */
struct Decoded
{
    std::vector<std::uint8_t> data;
    std::int64_t count = 0;
    int width = 0, height = 0, channels = 0;
};

/*
One file, open. Its frames go through a graph of filters written as FFmpeg writes them, between the labels [in] and [out]
(empty: no filter). An object belongs to one thread at a time.
*/
class Source
{
public:
    Source(const std::string& path, AVMediaType kind, bool still);
    const std::vector<Stream>& streams() const { return found; }
    /* A still picture's size may stand in the picture alone (Exif): decodes it, keeps it, corrects the stream. */
    void peek(int stream);
    /* The part [start, start + length) in seconds; length less than 0: to the end. still: the first picture alone.
       channels, sample_rate: of the sound that comes out, after the filters. */
    Decoded decode(int stream, double start, double length, const std::string& graph, bool still, int channels, int sample_rate);

private:
    std::string path;
    AVMediaType kind;
    Format format;
    std::vector<Stream> found;
    Decoder open(int stream, bool still);
    bool next(AVCodecContext* decoder, int stream, AVFrame* frame);     // false: there are no more
    std::int64_t offset = 0;                                // added to all times, in microseconds
    bool drained = false;                                   // the file has been read to its end
    Frame first;                                            // what peek decoded
    int first_of = -1;
};

/* A picture that is in memory already, (height, width, channels) of 8 bits, through a graph. */
Decoded filter_picture(const std::uint8_t* pixels, int width, int height, int channels, const std::string& graph);

} // namespace m00nny::media
#endif // LIBM00NNY_MEDIA_SOURCE_H
